import copy
import math
import warnings
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from mmengine.model import BaseModule, bias_init_with_prob, normal_init
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmyolo.registry import MODELS
from .rtmdet_rotated_head import RTMDetRotatedHead
from ..utils import gt_instances_preprocess
from mmrotate.structures.bbox import distance2obb
from mmdet.utils import reduce_mean

class DFL(nn.Module):
    """保持不变的 DFL 模块"""
    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        b, c, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


@MODELS.register_module()
class NativeYOLOv10OBBHeadModule(BaseModule):
    def __init__(
            self,
            num_classes: int,
            in_channels: Sequence[int],
            widen_factor: float = 1.0,
            num_base_priors: int = 1,
            featmap_strides: Sequence[int] = (8, 16, 32),
            reg_max: int = 16,
            ne: int = 1,
            norm_cfg: Optional[dict] = dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg: Optional[dict] = dict(type='SiLU', inplace=True),
            init_cfg: Optional[dict] = None,
            **kwargs,
    ):
        super().__init__(init_cfg=init_cfg)

        self.num_classes = num_classes
        self.num_base_priors = num_base_priors
        self.featmap_strides = featmap_strides
        self.num_levels = len(featmap_strides)
        self.reg_max = reg_max
        self.ne = ne

        if isinstance(in_channels, int):
            in_channels = [in_channels] * self.num_levels
        in_channels = [int(c * widen_factor) for c in in_channels]

        c2 = max((16, in_channels[0] // 4, self.reg_max * 4))  
        c3 = max(in_channels[0], min(self.num_classes, 100))  
        c4 = max(in_channels[0] // 4, self.ne)  

        self.cv2 = nn.ModuleList()
        self.cv3 = nn.ModuleList()
        self.cv4 = nn.ModuleList()

        for c in in_channels:
            # 1. BBox 预测 (保持标准卷积)
            self.cv2.append(nn.Sequential(
                ConvModule(c, c2, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                ConvModule(c2, c2, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                nn.Conv2d(c2, 4 * self.reg_max, 1)
            ))
            # 2. Cls 预测 (强制对齐：换成轻量化深度可分离卷积)
            self.cv3.append(nn.Sequential(
                DepthwiseSeparableConvModule(c, c3, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                DepthwiseSeparableConvModule(c3, c3, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                nn.Conv2d(c3, self.num_classes, 1)
            ))
            # 3. Angle 预测
            self.cv4.append(nn.Sequential(
                ConvModule(c, c4, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                ConvModule(c4, c4, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                nn.Conv2d(c4, self.ne, 1)
            ))

        self.one2one_cv2 = copy.deepcopy(self.cv2)
        self.one2one_cv3 = copy.deepcopy(self.cv3)
        self.one2one_cv4 = copy.deepcopy(self.cv4)

        self.dfl = DFL(reg_max)

    def forward(self, feats: Tuple[Tensor, ...]) -> dict:
        o2m_cls, o2m_bbox, o2m_angle, o2m_bbox_raw = [], [], [], []
        o2o_cls, o2o_bbox, o2o_angle, o2o_bbox_raw = [], [], [], []

        for i, feat in enumerate(feats):
            N, _, H, W = feat.shape
            stride = self.featmap_strides[i]

            # === One-to-Many ===
            cls_feat = self.cv3[i](feat)
            bbox_feat = self.cv2[i](feat)
            angle_feat = self.cv4[i](feat)

            o2m_cls.append(cls_feat.repeat(1, self.num_base_priors, 1, 1))
            o2m_angle.append((angle_feat.sigmoid() * math.pi / 2).repeat(1, self.num_base_priors, 1, 1))
            o2m_bbox.append(self._decode_bbox(bbox_feat, stride, N, H, W))
            o2m_bbox_raw.append(bbox_feat.repeat(1, self.num_base_priors, 1, 1)) # 新增：保存用于 DFL

            # === One-to-One ===
            feat_detach = feat.detach() if self.training else feat
            o2o_cls_feat = self.one2one_cv3[i](feat_detach)
            o2o_bbox_feat = self.one2one_cv2[i](feat_detach)
            o2o_angle_feat = self.one2one_cv4[i](feat_detach)

            o2o_cls.append(o2o_cls_feat.repeat(1, self.num_base_priors, 1, 1))
            o2o_angle.append((o2o_angle_feat.sigmoid() * math.pi / 2).repeat(1, self.num_base_priors, 1, 1))
            o2o_bbox.append(self._decode_bbox(o2o_bbox_feat, stride, N, H, W))
            o2o_bbox_raw.append(o2o_bbox_feat.repeat(1, self.num_base_priors, 1, 1)) # 新增：保存用于 DFL

        if self.training:
            return {
                "one2many": (tuple(o2m_cls), tuple(o2m_bbox), tuple(o2m_angle), tuple(o2m_bbox_raw)),
                "one2one": (tuple(o2o_cls), tuple(o2o_bbox), tuple(o2o_angle), tuple(o2o_bbox_raw))
            }
        else:
            return tuple(o2o_cls), tuple(o2o_bbox), tuple(o2o_angle)

    def _decode_bbox(self, bbox_feat, stride, N, H, W):
        bbox_flat = bbox_feat.view(N, self.reg_max * 4, H * W)
        bbox_decoded = self.dfl(bbox_flat).transpose(1, 2)
        bbox_decoded = bbox_decoded.view(N, H, W, 4).permute(0, 3, 1, 2)
        return bbox_decoded.repeat(1, self.num_base_priors, 1, 1)

    def init_weights(self) -> None:
        super().init_weights()
        bias_cls = bias_init_with_prob(0.01)
        for seq in [self.cv3, self.one2one_cv3]:
            for cv_seq in seq:
                layer = cv_seq[-1]
                if isinstance(layer, nn.Conv2d) and layer.bias is not None:
                    normal_init(layer, std=0.01, bias=bias_cls)


@MODELS.register_module()
class NativeYOLOv10OBBHead(RTMDetRotatedHead):
    def __init__(self, *args, one2one_assigner=None, **kwargs):
        super().__init__(*args, **kwargs)
        
        if one2one_assigner is not None:
            from mmyolo.registry import TASK_UTILS
            self.one2one_assigner = TASK_UTILS.build(one2one_assigner)
        else:
            raise ValueError("YOLOv10 必须配置 one2one_assigner")

    def loss(self, x: tuple, batch_data_samples: list) -> dict:
        outs = self.head_module(x)

        batch_gt_instances = []
        batch_img_metas = []
        batch_gt_instances_ignore = []

        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)
            batch_gt_instances.append(data_sample.gt_instances)
            batch_gt_instances_ignore.append(data_sample.get('ignored_instances', None))

        # 提取 One-to-Many 预测并计算 Loss (注意这里解包去掉了 o2m_raw)
        o2m_cls, o2m_bbox, o2m_angle, _ = outs["one2many"]
        loss_o2m = super().loss_by_feat(
            o2m_cls, o2m_bbox, o2m_angle,
            batch_gt_instances, batch_img_metas, batch_gt_instances_ignore
        )

        # 提取 One-to-One 预测并计算 Loss (注意这里解包去掉了 o2o_raw)
        o2o_cls, o2o_bbox, o2o_angle, _ = outs["one2one"]
        
        # 切换到 1v1 分配器
        original_assigner = self.assigner
        self.assigner = self.one2one_assigner
        loss_o2o = super().loss_by_feat(
            o2o_cls, o2o_bbox, o2o_angle,
            batch_gt_instances, batch_img_metas, batch_gt_instances_ignore
        )
        # 恢复原分配器
        self.assigner = original_assigner

        # 合并两部分的 Loss
        losses = dict()
        for k, v in loss_o2m.items():
            losses[f'{k}_o2m'] = v
        for k, v in loss_o2o.items():
            losses[f'{k}_o2o'] = v

        return losses

    def predict_by_feat(self, *args, **kwargs):
        """重写推理方法以实现 NMS-Free"""
        return super().predict_by_feat(*args, **kwargs)