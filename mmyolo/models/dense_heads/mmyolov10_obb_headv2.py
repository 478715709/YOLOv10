import copy
import math
import warnings
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from mmengine.model import BaseModule, bias_init_with_prob, normal_init
from mmcv.cnn import ConvModule
from mmyolo.registry import MODELS
from .rtmdet_rotated_head import RTMDetRotatedHead


class DFL(nn.Module):
    """Integral module of Distribution Focal Loss (DFL).
    Reimplemented to remove ultralytics dependency.
    """

    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        # x shape: (batch_size, 4 * reg_max, H * W)
        b, c, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


@MODELS.register_module()
class NativeYOLOv10OBBHeadModule(BaseModule):
    """MMYOLO native implementation of YOLOv10 OBB Head Module.
    Completely removes ultralytics dependency and includes v10 dual-branch design.
    """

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

        # Apply widen_factor
        if isinstance(in_channels, int):
            in_channels = [in_channels] * self.num_levels
        in_channels = [int(c * widen_factor) for c in in_channels]

        c2 = max((16, in_channels[0] // 4, self.reg_max * 4))  # bbox channels
        c3 = max(in_channels[0], min(self.num_classes, 100))  # cls channels
        c4 = max(in_channels[0] // 4, self.ne)  # angle channels

        self.cv2 = nn.ModuleList()
        self.cv3 = nn.ModuleList()
        self.cv4 = nn.ModuleList()

        for c in in_channels:
            # 1. BBox Reg Branch
            self.cv2.append(nn.Sequential(
                ConvModule(c, c2, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                ConvModule(c2, c2, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                nn.Conv2d(c2, 4 * self.reg_max, 1)
            ))
            # 2. Classification Branch
            self.cv3.append(nn.Sequential(
                ConvModule(c, c3, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                ConvModule(c3, c3, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                nn.Conv2d(c3, self.num_classes, 1)
            ))
            # 3. Angle Prediction Branch
            self.cv4.append(nn.Sequential(
                ConvModule(c, c4, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                ConvModule(c4, c4, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                nn.Conv2d(c4, self.ne, 1)
            ))

        # 【核心差异补齐】：YOLOv10 的一对一 (One-to-One) 推理与训练独立分支
        self.one2one_cv2 = copy.deepcopy(self.cv2)
        self.one2one_cv3 = copy.deepcopy(self.cv3)
        self.one2one_cv4 = copy.deepcopy(self.cv4)

        self.dfl = DFL(reg_max)

    def forward(self, feats: Tuple[Tensor, ...]) -> dict:
        """Forward features from the upstream network.
        Returns a dict containing 'one2many' and 'one2one' predictions during training,
        and only 'one2one' predictions during inference.
        """
        # One-to-Many 预测收集
        o2m_cls, o2m_bbox, o2m_angle = [], [], []
        # One-to-One 预测收集
        o2o_cls, o2o_bbox, o2o_angle = [], [], []

        for i, feat in enumerate(feats):
            N, _, H, W = feat.shape
            stride = self.featmap_strides[i]


            cls_feat = self.cv3[i](feat)
            bbox_feat = self.cv2[i](feat)
            angle_feat = self.cv4[i](feat)


            o2m_cls.append(cls_feat.repeat(1, self.num_base_priors, 1, 1))
            o2m_angle.append(angle_feat.repeat(1, self.num_base_priors, 1, 1))
            o2m_bbox.append(self._decode_bbox(bbox_feat, stride, N, H, W))

            feat_detach = feat.detach() if self.training else feat

            o2o_cls_feat = self.one2one_cv3[i](feat_detach)
            o2o_bbox_feat = self.one2one_cv2[i](feat_detach)
            o2o_angle_feat = self.one2one_cv4[i](feat_detach)


            o2o_cls.append(o2o_cls_feat.repeat(1, self.num_base_priors, 1, 1))
            o2o_angle.append(o2o_angle_feat.repeat(1, self.num_base_priors, 1, 1))
            o2o_bbox.append(self._decode_bbox(o2o_bbox_feat, stride, N, H, W))

        if self.training:
            return {
                "one2many": (tuple(o2m_cls), tuple(o2m_bbox), tuple(o2m_angle)),
                "one2one": (tuple(o2o_cls), tuple(o2o_bbox), tuple(o2o_angle))
            }
        else:
            return tuple(o2o_cls), tuple(o2o_bbox), tuple(o2o_angle)

    def _decode_bbox(self, bbox_feat, stride, N, H, W):
        """Helper to decode DFL format bbox to tblr format."""
        bbox_flat = bbox_feat.view(N, self.reg_max * 4, H * W)
        bbox_decoded = self.dfl(bbox_flat)  # (N, 4, H * W)
        bbox_decoded = bbox_decoded.transpose(1, 2)  # (N, H * W, 4)


        bbox_decoded = bbox_decoded.view(N, H, W, 4).permute(0, 3, 1, 2)
        return bbox_decoded.repeat(1, self.num_base_priors, 1, 1)

    def init_weights(self) -> None:
        """Initialize weights of the head."""
        super().init_weights()
        bias_cls = bias_init_with_prob(0.01)
        for seq in [self.cv3, self.one2one_cv3]:
            for cv_seq in seq:
                layer = cv_seq[-1]
                if layer.bias is not None:
                    normal_init(layer, std=0.01, bias=bias_cls)


@MODELS.register_module()
class NativeYOLOv10OBBHead(RTMDetRotatedHead):
    """Native YOLOv10 OBB Head wrapper.

    继承自 RTMDetRotatedHead，专门用于处理 YOLOv10 的双分支结构
    (One-to-Many 和 One-to-One) 以及 NMS-Free 推理。
    """

    def __init__(self, *args, one2one_assigner: Optional[dict] = None, **kwargs):
        super().__init__(*args, **kwargs)

        # 构建 YOLOv10 核心的 One-to-One 分配器
        if one2one_assigner is not None:
            # 引入 TASK_UTILS 构建 assigner
            from mmyolo.registry import TASK_UTILS
            self.one2one_assigner = TASK_UTILS.build(one2one_assigner)
        else:
            raise ValueError("YOLOv10 必须配置 one2one_assigner (例如 v10 的 Top-1 匹配器)")

    def loss(self, x: tuple, batch_data_samples: list) -> dict:
        """重写最外层的 loss 方法，拦截 head_module 产生的双分支字典"""
        outs = self.head_module(x)

        # 提取 GT 数据 (标准的 MMDetection 提取方式)
        batch_gt_instances = []
        batch_img_metas = []
        batch_gt_instances_ignore = []

        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)
            batch_gt_instances.append(data_sample.gt_instances)
            if 'ignored_instances' in data_sample:
                batch_gt_instances_ignore.append(data_sample.ignored_instances)
            else:
                batch_gt_instances_ignore.append(None)

        # 2. 计算 One-to-Many 损失
        o2m_outs = outs["one2many"]
        loss_o2m = self.loss_by_feat(
            *o2m_outs,
            batch_gt_instances=batch_gt_instances,
            batch_img_metas=batch_img_metas,
            batch_gt_instances_ignore=batch_gt_instances_ignore
        )

        # 3. 计算 One-to-One 损失
        o2o_outs = outs["one2one"]

        original_assigner = self.assigner
        self.assigner = self.one2one_assigner
        loss_o2o = self.loss_by_feat(
            *o2o_outs,
            batch_gt_instances=batch_gt_instances,
            batch_img_metas=batch_img_metas,
            batch_gt_instances_ignore=batch_gt_instances_ignore
        )
        self.assigner = original_assigner

        # 4. 合并两部分的 Loss
        losses = dict()
        for k, v in loss_o2m.items():
            losses[f'{k}_o2m'] = v
        for k, v in loss_o2o.items():
            losses[f'{k}_o2o'] = v

        return losses

    def predict_by_feat(self, *args, **kwargs):

        return super().predict_by_feat(*args, **kwargs)