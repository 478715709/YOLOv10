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
from mmdet.structures.bbox.transforms import bbox_cxcywh_to_xyxy, scale_boxes
from mmdet.structures.bbox import HorizontalBoxes, distance2bbox
from .rtmdet_rotated_head import RTMDetRotatedHead
from mmdet.utils import (ConfigType, InstanceList, OptConfigType,
                         OptInstanceList, OptMultiConfig, reduce_mean)
from ..utils import gt_instances_preprocess

try:
    from mmrotate.structures.bbox import RotatedBoxes, distance2obb
    MMROTATE_AVAILABLE = True
except ImportError:
    RotatedBoxes = None
    distance2obb = None
    MMROTATE_AVAILABLE = False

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
class NativeYOLOv10OBBHeadModule_5(BaseModule):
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

            # ========================
            # 1. One-to-Many Branch (用于辅助训练)
            # ========================
            cls_feat = self.cv3[i](feat)
            bbox_feat = self.cv2[i](feat)
            angle_feat = self.cv4[i](feat)

            # 修复：移除 angle 的 sigmoid 激活和 math.pi/2 映射，直接交由 Coder 去解算
            o2m_cls.append(cls_feat.repeat(1, self.num_base_priors, 1, 1))
            o2m_angle.append(angle_feat.repeat(1, self.num_base_priors, 1, 1))
            o2m_bbox.append(self._decode_bbox(bbox_feat, stride, N, H, W))

            # ========================
            # 2. One-to-One Branch (用于 NMS-Free 推理)
            # ========================
            # YOLOv10 关键：one2one 分支通常会 detach 梯度（取决于具体实现，这里保持与 Ultra 对齐的纯前向）
            feat_detach = feat.detach() if self.training else feat

            o2o_cls_feat = self.one2one_cv3[i](feat_detach)
            o2o_bbox_feat = self.one2one_cv2[i](feat_detach)
            o2o_angle_feat = self.one2one_cv4[i](feat_detach)

            # 修复：同样移除 sigmoid 和映射
            o2o_cls.append(o2o_cls_feat.repeat(1, self.num_base_priors, 1, 1))
            o2o_angle.append(o2o_angle_feat.repeat(1, self.num_base_priors, 1, 1))
            o2o_bbox.append(self._decode_bbox(o2o_bbox_feat, stride, N, H, W))

        # 训练时返回两套结果以计算双重 Loss，推理时只返回 one2one 实现 NMS-Free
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

        # 修复：注释掉乘以 stride 的代码，父类的 bbox_coder (DistanceAnglePointCoder) 会负责缩放真实的物理尺寸！
        # bbox_decoded = bbox_decoded * stride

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
class NativeYOLOv10OBBHead_5(RTMDetRotatedHead):
    """Native YOLOv10 OBB Head wrapper.

    继承自 RTMDetRotatedHead，专门用于处理 YOLOv10 的双分支结构
    (One-to-Many 和 One-to-One) 以及 NMS-Free 推理。
    完全对齐 YOLOv10 官方的 train_cfg 双 assigner 配置风格。
    """

    def __init__(self, *args, **kwargs):
        # 1. 拦截 train_cfg
        train_cfg = kwargs.get('train_cfg', None)

        # 为了防止父类 (BaseDenseHead) 初始化时找不到 'assigner' 报错
        # 我们把 'one2many_assigner' 伪装成默认的 'assigner' 传给父类
        if train_cfg is not None:
            if 'assigner' not in train_cfg and 'one2many_assigner' in train_cfg:
                train_cfg['assigner'] = train_cfg['one2many_assigner']

        # 2. 调用父类初始化
        super().__init__(*args, **kwargs)

        # 3. 引入 TASK_UTILS 构建 YOLOv10 的专属双分配器
        from mmyolo.registry import TASK_UTILS
        if train_cfg is not None:
            # 构建 One-to-Many 分配器
            if 'one2many_assigner' in train_cfg:
                self.one2many_assigner = TASK_UTILS.build(train_cfg['one2many_assigner'])


            # 构建 One-to-One 分配器
            if 'one2one_assigner' in train_cfg:
                self.one2one_assigner = TASK_UTILS.build(train_cfg['one2one_assigner'])
            else:
                raise ValueError("YOLOv10 train_cfg 中必须配置 one2one_assigner!")
        else:
            self.one2many_assigner = None
            self.one2one_assigner = None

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

        # 备份原本的 assigner

        # 2. 计算 One-to-Many 损失
        o2m_outs = outs["one2many"]
        loss_o2m = self.loss_by_feat_o2m(
            *o2m_outs,
            batch_gt_instances=batch_gt_instances,
            batch_img_metas=batch_img_metas,
            batch_gt_instances_ignore=batch_gt_instances_ignore
        )

        # 3. 计算 One-to-One 损失
        o2o_outs = outs["one2one"]
        loss_o2o = self.loss_by_feat_o2o(
            *o2o_outs,
            batch_gt_instances=batch_gt_instances,
            batch_img_metas=batch_img_metas,
            batch_gt_instances_ignore=batch_gt_instances_ignore
        )


        # 4. 合并两部分的 Loss
        losses = dict()
        for k, v in loss_o2m.items():
            losses[f'{k}_o2m'] = v
        for k, v in loss_o2o.items():
            losses[f'{k}_o2o'] = v

        return losses

    def predict_by_feat(self, *args, **kwargs):
        """重写推理方法以实现 NMS-Free"""
        # 在推理时，head_module 只会返回 one2one 的元组，所以直接调父类解析即可
        return super().predict_by_feat(*args, **kwargs)

    def loss_by_feat_o2o(
            self,
            cls_scores: List[Tensor],
            bbox_preds: List[Tensor],
            angle_preds: List[Tensor],
            batch_gt_instances: InstanceList,
            batch_img_metas: List[dict],
            batch_gt_instances_ignore: OptInstanceList = None) -> dict:
        """Compute losses of the head.

        Args:
            cls_scores (list[Tensor]): Box scores for each scale level
                Has shape (N, num_anchors * num_classes, H, W)
            bbox_preds (list[Tensor]): Decoded box for each scale
                level with shape (N, num_anchors * 4, H, W) in
                [tl_x, tl_y, br_x, br_y] format.
            angle_preds (list[Tensor]): Angle prediction for each scale
                level with shape (N, num_anchors * angle_out_dim, H, W).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance.  It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], Optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        num_imgs = len(batch_img_metas)
        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.prior_generator.num_levels

        gt_info = gt_instances_preprocess(batch_gt_instances, num_imgs)
        gt_labels = gt_info[:, :, :1]
        gt_bboxes = gt_info[:, :, 1:]  # xywha
        pad_bbox_flag = (gt_bboxes.sum(-1, keepdim=True) > 0).float()

        device = cls_scores[0].device

        # If the shape does not equal, generate new one
        if featmap_sizes != self.featmap_sizes_train:
            self.featmap_sizes_train = featmap_sizes
            mlvl_priors_with_stride = self.prior_generator.grid_priors(
                featmap_sizes, device=device, with_stride=True)
            self.flatten_priors_train = torch.cat(
                mlvl_priors_with_stride, dim=0)

        flatten_cls_scores = torch.cat([
            cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                  self.cls_out_channels)
            for cls_score in cls_scores
        ], 1).contiguous()

        flatten_tblrs = torch.cat([
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ], 1)
        flatten_tblrs = flatten_tblrs * self.flatten_priors_train[..., -1,
                                                                  None]
        flatten_angles = torch.cat([
            angle_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1, self.angle_out_dim) for angle_pred in angle_preds
        ], 1)
        flatten_decoded_angle = self.angle_coder.decode(
            flatten_angles, keepdim=True)
        flatten_tblra = torch.cat([flatten_tblrs, flatten_decoded_angle],
                                  dim=-1)
        flatten_rbboxes = distance2obb(
            self.flatten_priors_train[..., :2],
            flatten_tblra,
            angle_version=self.angle_version)
        if self.use_hbbox_loss:
            flatten_hbboxes = distance2bbox(self.flatten_priors_train[..., :2],
                                            flatten_tblrs)

        assigned_result = self.one2one_assigner(flatten_rbboxes.detach(),
                                        flatten_cls_scores.detach(),
                                        self.flatten_priors_train, gt_labels,
                                        gt_bboxes, pad_bbox_flag)

        labels = assigned_result['assigned_labels'].reshape(-1)
        label_weights = assigned_result['assigned_labels_weights'].reshape(-1)
        bbox_targets = assigned_result['assigned_bboxes'].reshape(-1, 5)
        assign_metrics = assigned_result['assign_metrics'].reshape(-1)
        cls_preds = flatten_cls_scores.reshape(-1, self.num_classes)

        # FG cat_id: [0, num_classes -1], BG cat_id: num_classes
        bg_class_ind = self.num_classes
        pos_inds = ((labels >= 0)
                    & (labels < bg_class_ind)).nonzero().squeeze(1)
        avg_factor = reduce_mean(assign_metrics.sum()).clamp_(min=1).item()

        loss_cls = self.loss_cls(
            cls_preds, (labels, assign_metrics),
            label_weights,
            avg_factor=avg_factor)

        pos_bbox_targets = bbox_targets[pos_inds]

        if self.use_hbbox_loss:
            bbox_preds = flatten_hbboxes.reshape(-1, 4)
            pos_bbox_targets = bbox_cxcywh_to_xyxy(pos_bbox_targets[:, :4])
        else:
            bbox_preds = flatten_rbboxes.reshape(-1, 5)
        angle_preds = flatten_angles.reshape(-1, self.angle_out_dim)

        if len(pos_inds) > 0:
            loss_bbox = self.loss_bbox(
                bbox_preds[pos_inds],
                pos_bbox_targets,
                weight=assign_metrics[pos_inds],
                avg_factor=avg_factor)
            loss_angle = angle_preds.sum() * 0
            if self.loss_angle is not None:
                pos_angle_targets = bbox_targets[pos_inds][:, 4:5]
                pos_angle_targets = self.angle_coder.encode(pos_angle_targets)
                loss_angle = self.loss_angle(
                    angle_preds[pos_inds],
                    pos_angle_targets,
                    weight=assign_metrics[pos_inds],
                    avg_factor=avg_factor)
        else:
            loss_bbox = bbox_preds.sum() * 0
            loss_angle = angle_preds.sum() * 0

        losses = dict()
        losses['loss_cls'] = loss_cls
        losses['loss_bbox'] = loss_bbox
        if self.loss_angle is not None:
            losses['loss_angle'] = loss_angle

        return losses



    def loss_by_feat_o2m(
            self,
            cls_scores: List[Tensor],
            bbox_preds: List[Tensor],
            angle_preds: List[Tensor],
            batch_gt_instances: InstanceList,
            batch_img_metas: List[dict],
            batch_gt_instances_ignore: OptInstanceList = None) -> dict:
        """Compute losses of the head.

        Args:
            cls_scores (list[Tensor]): Box scores for each scale level
                Has shape (N, num_anchors * num_classes, H, W)
            bbox_preds (list[Tensor]): Decoded box for each scale
                level with shape (N, num_anchors * 4, H, W) in
                [tl_x, tl_y, br_x, br_y] format.
            angle_preds (list[Tensor]): Angle prediction for each scale
                level with shape (N, num_anchors * angle_out_dim, H, W).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance.  It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], Optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        num_imgs = len(batch_img_metas)
        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.prior_generator.num_levels

        gt_info = gt_instances_preprocess(batch_gt_instances, num_imgs)
        gt_labels = gt_info[:, :, :1]
        gt_bboxes = gt_info[:, :, 1:]  # xywha
        pad_bbox_flag = (gt_bboxes.sum(-1, keepdim=True) > 0).float()

        device = cls_scores[0].device

        # If the shape does not equal, generate new one
        if featmap_sizes != self.featmap_sizes_train:
            self.featmap_sizes_train = featmap_sizes
            mlvl_priors_with_stride = self.prior_generator.grid_priors(
                featmap_sizes, device=device, with_stride=True)
            self.flatten_priors_train = torch.cat(
                mlvl_priors_with_stride, dim=0)

        flatten_cls_scores = torch.cat([
            cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                  self.cls_out_channels)
            for cls_score in cls_scores
        ], 1).contiguous()

        flatten_tblrs = torch.cat([
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ], 1)
        flatten_tblrs = flatten_tblrs * self.flatten_priors_train[..., -1,
                                                                  None]
        flatten_angles = torch.cat([
            angle_pred.permute(0, 2, 3, 1).reshape(
                num_imgs, -1, self.angle_out_dim) for angle_pred in angle_preds
        ], 1)
        flatten_decoded_angle = self.angle_coder.decode(
            flatten_angles, keepdim=True)
        flatten_tblra = torch.cat([flatten_tblrs, flatten_decoded_angle],
                                  dim=-1)
        flatten_rbboxes = distance2obb(
            self.flatten_priors_train[..., :2],
            flatten_tblra,
            angle_version=self.angle_version)
        if self.use_hbbox_loss:
            flatten_hbboxes = distance2bbox(self.flatten_priors_train[..., :2],
                                            flatten_tblrs)

        assigned_result = self.one2many_assigner(flatten_rbboxes.detach(),
                                        flatten_cls_scores.detach(),
                                        self.flatten_priors_train, gt_labels,
                                        gt_bboxes, pad_bbox_flag)

        labels = assigned_result['assigned_labels'].reshape(-1)
        label_weights = assigned_result['assigned_labels_weights'].reshape(-1)
        bbox_targets = assigned_result['assigned_bboxes'].reshape(-1, 5)
        assign_metrics = assigned_result['assign_metrics'].reshape(-1)
        cls_preds = flatten_cls_scores.reshape(-1, self.num_classes)

        # FG cat_id: [0, num_classes -1], BG cat_id: num_classes
        bg_class_ind = self.num_classes
        pos_inds = ((labels >= 0)
                    & (labels < bg_class_ind)).nonzero().squeeze(1)
        avg_factor = reduce_mean(assign_metrics.sum()).clamp_(min=1).item()

        loss_cls = self.loss_cls(
            cls_preds, (labels, assign_metrics),
            label_weights,
            avg_factor=avg_factor)

        pos_bbox_targets = bbox_targets[pos_inds]

        if self.use_hbbox_loss:
            bbox_preds = flatten_hbboxes.reshape(-1, 4)
            pos_bbox_targets = bbox_cxcywh_to_xyxy(pos_bbox_targets[:, :4])
        else:
            bbox_preds = flatten_rbboxes.reshape(-1, 5)
        angle_preds = flatten_angles.reshape(-1, self.angle_out_dim)

        if len(pos_inds) > 0:
            loss_bbox = self.loss_bbox(
                bbox_preds[pos_inds],
                pos_bbox_targets,
                weight=assign_metrics[pos_inds],
                avg_factor=avg_factor)
            loss_angle = angle_preds.sum() * 0
            if self.loss_angle is not None:
                pos_angle_targets = bbox_targets[pos_inds][:, 4:5]
                pos_angle_targets = self.angle_coder.encode(pos_angle_targets)
                loss_angle = self.loss_angle(
                    angle_preds[pos_inds],
                    pos_angle_targets,
                    weight=assign_metrics[pos_inds],
                    avg_factor=avg_factor)
        else:
            loss_bbox = bbox_preds.sum() * 0
            loss_angle = angle_preds.sum() * 0

        losses = dict()
        losses['loss_cls'] = loss_cls
        losses['loss_bbox'] = loss_bbox
        if self.loss_angle is not None:
            losses['loss_angle'] = loss_angle

        return losses
