# Copyright (c) OpenMMLab. All rights reserved.
import copy
import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
from mmdet.models.utils import filter_scores_and_topk, multi_apply
from mmdet.utils import (ConfigType, OptConfigType, OptInstanceList,
                         OptMultiConfig, reduce_mean)

from mmdet.utils import InstanceList
from mmdet.structures import SampleList
from mmengine.config import ConfigDict
from mmengine.dist import get_dist_info
from mmengine.model import BaseModule, normal_init
from mmdet.structures.bbox import bbox_overlaps
from mmengine.structures import InstanceData
from torch import Tensor

from mmyolo.registry import MODELS, TASK_UTILS
from mmyolo.models.utils import gt_instances_preprocess, make_divisible
from mmdet.models.dense_heads.base_dense_head import BaseDenseHead
try:
    from mmrotate.structures.bbox import RotatedBoxes, distance2obb
    MMROTATE_AVAILABLE = True
except ImportError:
    RotatedBoxes = None
    distance2obb = None
    MMROTATE_AVAILABLE = False

@MODELS.register_module()
class YOLOv8ObbHeadModule(BaseModule):
    """YOLOv8ObbHeadModule head module used in `YOLOv8`.

    Args:
        num_classes (int): Number of categories excluding the background
            category.
        in_channels (Union[int, Sequence]): Number of channels in the input
            feature map.
        widen_factor (float): Width multiplier, multiply number of
            channels in each layer by this amount. Defaults to 1.0.
        num_base_priors (int): The number of priors (points) at a point
            on the feature grid.
        featmap_strides (Sequence[int]): Downsample factor of each feature map.
             Defaults to [8, 16, 32].
        reg_max (int): Max value of integral set :math: ``{0, ..., reg_max-1}``
            in QFL setting. Defaults to 16.
        norm_cfg (:obj:`ConfigDict` or dict): Config dict for normalization
            layer. Defaults to dict(type='BN', momentum=0.03, eps=0.001).
        act_cfg (:obj:`ConfigDict` or dict): Config dict for activation layer.
            Defaults to None.
        init_cfg (:obj:`ConfigDict` or list[:obj:`ConfigDict`] or dict or
            list[dict], optional): Initialization config dict.
            Defaults to None.
    """

    def __init__(self,
                 num_classes: int,
                 in_channels: Union[int, Sequence],
                 widen_factor: float = 1.0,
                 num_base_priors: int = 1,
                 featmap_strides: Sequence[int] = (8, 16, 32),
                 reg_max: int = 16,
                 angle_out_dim: int = 1,
                 norm_cfg: ConfigType = dict(
                     type='BN', momentum=0.03, eps=0.001),
                 act_cfg: ConfigType = dict(type='SiLU', inplace=True),
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg=init_cfg)
        self.num_classes = num_classes
        self.featmap_strides = featmap_strides
        self.num_levels = len(self.featmap_strides)
        self.num_base_priors = num_base_priors
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.in_channels = in_channels
        self.angle_out_dim = angle_out_dim
        self.reg_max = reg_max

        in_channels = []
        for channel in self.in_channels:
            channel = make_divisible(channel, widen_factor)
            in_channels.append(channel)
        self.in_channels = in_channels

        self.one2many_init_layers()
        self.one2one_init_layers()

    def init_weights(self, prior_prob=0.01):
        """Initialize the weight and bias of PPYOLOE head."""
        super().init_weights()
        for one2many_reg_pred, one2many_cls_pred, one2one_reg_pred, one2one_cls_pred, stride in zip(self.one2many_reg_preds,
                                                                                                    self.one2many_cls_preds,
                                                                                                    self.one2one_reg_preds,
                                                                                                    self.one2one_cls_preds,
                                                                                                    self.featmap_strides):
            one2many_reg_pred[-1].bias.data[:] = 1.0  # box
            one2one_reg_pred[-1].bias.data[:] = 1.0  # box
            
            # cls (.01 objects, 80 classes, 640 img)
            one2many_cls_pred[-1].bias.data[:self.num_classes] = math.log(5 / self.num_classes / (640 / stride)**2)
            one2one_cls_pred[-1].bias.data[:self.num_classes] = math.log(5 / self.num_classes / (640 / stride)**2)

        for one2many_ang, one2one_ang in zip(self.one2many_ang_preds, self.one2one_ang_preds):
            normal_init(one2many_ang, std=0.01)
            normal_init(one2one_ang, std=0.01)


    def one2many_init_layers(self):
        """initialize conv layers in YOLOv8 head."""
        # Init decouple head
        self.one2many_cls_preds = nn.ModuleList()
        self.one2many_reg_preds = nn.ModuleList()
        self.one2many_ang_preds = nn.ModuleList()

        reg_out_channels = max((16, self.in_channels[0] // 4, self.reg_max * 4))
        cls_out_channels = max(self.in_channels[0], self.num_classes)

        for i in range(self.num_levels):
            self.one2many_reg_preds.append(
                nn.Sequential(
                    ConvModule(
                        in_channels=self.in_channels[i],
                        out_channels=reg_out_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg),
                    ConvModule(
                        in_channels=reg_out_channels,
                        out_channels=reg_out_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg),
                    nn.Conv2d(
                        in_channels=reg_out_channels,
                        out_channels=4 * self.reg_max,
                        kernel_size=1)))
            self.one2many_cls_preds.append(
                nn.Sequential(
                    ConvModule(
                        in_channels=self.in_channels[i],
                        out_channels=cls_out_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg),
                    ConvModule(
                        in_channels=cls_out_channels,
                        out_channels=cls_out_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg),
                    nn.Conv2d(
                        in_channels=cls_out_channels,
                        out_channels=self.num_classes,
                        kernel_size=1)))
            self.one2many_ang_preds.append(
                nn.Conv2d(
                    in_channels=self.in_channels[i],
                    out_channels=self.num_base_priors * self.angle_out_dim,
                    kernel_size=1))

        proj = torch.arange(self.reg_max, dtype=torch.float)
        self.register_buffer('one2many_proj', proj, persistent=False)

    def one2one_init_layers(self):
        """initialize conv layers in YOLOv8 head."""
        # Init decouple head
        self.one2one_cls_preds = nn.ModuleList()
        self.one2one_reg_preds = nn.ModuleList()
        self.one2one_ang_preds = nn.ModuleList()

        reg_out_channels = max((16, self.in_channels[0] // 4, self.reg_max * 4))
        cls_out_channels = max(self.in_channels[0], self.num_classes)
        c3 = max(self.in_channels[0], min(self.num_classes, 100))
        for i in range(self.num_levels):
            self.one2one_reg_preds.append(
                nn.Sequential(
                    ConvModule(in_channels=self.in_channels[i],
                               out_channels=reg_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    ConvModule(in_channels=reg_out_channels,
                               out_channels=reg_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    nn.Conv2d(in_channels=reg_out_channels,
                              out_channels=4 * self.reg_max,
                              kernel_size=1)
                    )
                    )
            self.one2one_cls_preds.append(
                nn.Sequential(
                        ConvModule(in_channels=self.in_channels[i],
                                out_channels=self.in_channels[i],
                                kernel_size=3,
                                stride=1,
                                groups=self.in_channels[i],
                                padding=1,
                                norm_cfg=self.norm_cfg,
                                act_cfg=self.act_cfg),
                        ConvModule(in_channels=self.in_channels[i],
                                out_channels=c3,
                                kernel_size=1,
                                stride=1,
                                padding=0,
                                norm_cfg=self.norm_cfg,
                                act_cfg=self.act_cfg), 
                        ConvModule(in_channels=c3,
                                out_channels=c3,
                                kernel_size=3,
                                groups=c3,
                                stride=1,
                                padding=1,
                                norm_cfg=self.norm_cfg,
                                act_cfg=self.act_cfg),
                        ConvModule(in_channels=c3,
                                out_channels=c3,
                                kernel_size=1,
                                stride=1,
                                padding=0,
                                norm_cfg=self.norm_cfg,
                                act_cfg=self.act_cfg),
                        nn.Conv2d(in_channels=c3,
                                out_channels=self.num_classes,
                                kernel_size=1)
                    )
                )
            self.one2one_ang_preds.append(
                nn.Conv2d(
                    in_channels=self.in_channels[i],
                    out_channels=self.num_base_priors * self.angle_out_dim,
                    kernel_size=1))

        proj = torch.arange(self.reg_max, dtype=torch.float)
        self.register_buffer('one2one_proj', proj, persistent=False)

    def forward_one2many(self, x: Tuple[Tensor]) -> Tuple[List]:
        """Forward features from the upstream network.

        Args:
            x (Tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.
        Returns:
            Tuple[List]: A tuple of multi-level classification scores, bbox
            predictions
        """
        assert len(x) == self.num_levels
        
        # return multi_apply(self.one2many_forward_single, x, self.one2many_cls_preds, self.one2many_reg_preds)
        return multi_apply(self.one2many_forward_single, x, self.one2many_cls_preds, self.one2many_reg_preds, self.one2many_ang_preds)

    def forward_one2one(self, x: Tuple[Tensor]) -> Tuple[List]:
        """Forward features from the upstream network.

        Args:
            x (Tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.
        Returns:
            Tuple[List]: A tuple of multi-level classification scores, bbox
            predictions
        """
        assert len(x) == self.num_levels
        return multi_apply(self.one2one_forward_single, x, self.one2one_cls_preds, self.one2one_reg_preds, self.one2one_ang_preds)


    def one2many_forward_single(self, x: torch.Tensor, cls_pred: nn.ModuleList,
                                reg_pred: nn.ModuleList, ang_pred: nn.ModuleList) -> Tuple:
        """Forward feature of a single scale level."""
        b, _, h, w = x.shape
        cls_logit = cls_pred(x)
        bbox_dist_preds = reg_pred(x)
        angle_preds = ang_pred(x)
        if self.reg_max > 1:
            bbox_dist_preds = bbox_dist_preds.reshape([-1, 4, self.reg_max, h * w]).permute(0, 3, 1, 2)

            # TODO: The get_flops script cannot handle the situation of
            #  matmul, and needs to be fixed later
            # bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj)
            bbox_preds = bbox_dist_preds.softmax(3).matmul(self.one2many_proj.view([-1, 1])).squeeze(-1)
            bbox_preds = bbox_preds.transpose(1, 2).reshape(b, -1, h, w)
        else:
            bbox_preds = bbox_dist_preds
        if self.training:
            # return cls_logit, bbox_preds, bbox_dist_preds
            return cls_logit, bbox_preds, bbox_dist_preds, angle_preds
        else:
            return cls_logit, bbox_preds, angle_preds

    
    def one2one_forward_single(self, x: torch.Tensor, cls_pred: nn.ModuleList,
                               reg_pred: nn.ModuleList, ang_pred: nn.ModuleList) -> Tuple:
        """Forward feature of a single scale level."""
        b, _, h, w = x.shape
        cls_logit = cls_pred(x)
        bbox_dist_preds = reg_pred(x)
        angle_preds = ang_pred(x)
        if self.reg_max > 1:
            bbox_dist_preds = bbox_dist_preds.reshape([-1, 4, self.reg_max, h * w]).permute(0, 3, 1, 2)

            # TODO: The get_flops script cannot handle the situation of
            #  matmul, and needs to be fixed later
            # bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj)
            bbox_preds = bbox_dist_preds.softmax(3).matmul(self.one2one_proj.view([-1, 1])).squeeze(-1)
            bbox_preds = bbox_preds.transpose(1, 2).reshape(b, -1, h, w)
        else:
            bbox_preds = bbox_dist_preds
        
        if self.training:
            return cls_logit, bbox_preds, bbox_dist_preds, angle_preds
        else:
            return cls_logit, bbox_preds, angle_preds


@MODELS.register_module()
class YOLOv8ObbHead(BaseDenseHead):
    """YOLOv8ObbHead head used in `YOLOv8`.

    Args:
        head_module(:obj:`ConfigDict` or dict): Base module used for YOLOv8Head
        prior_generator(dict): Points generator feature maps
            in 2D points-based detectors.
        bbox_coder (:obj:`ConfigDict` or dict): Config of bbox coder.
        loss_cls (:obj:`ConfigDict` or dict): Config of classification loss.
        loss_bbox (:obj:`ConfigDict` or dict): Config of localization loss.
        loss_dfl (:obj:`ConfigDict` or dict): Config of Distribution Focal
            Loss.
        train_cfg (:obj:`ConfigDict` or dict, optional): Training config of
            anchor head. Defaults to None.
        test_cfg (:obj:`ConfigDict` or dict, optional): Testing config of
            anchor head. Defaults to None.
        init_cfg (:obj:`ConfigDict` or list[:obj:`ConfigDict`] or dict or
            list[dict], optional): Initialization config dict.
            Defaults to None.
    """

    def __init__(self,
                 head_module: ConfigType,
                 prior_generator: ConfigType = dict(
                     type='mmdet.MlvlPointGenerator',
                     offset=0.5,
                     strides=[8, 16, 32]),
                 bbox_coder: ConfigType = dict(type='DistanceAnglePointCoder'),
                 loss_cls: ConfigType = dict(
                     type='mmdet.CrossEntropyLoss',
                     use_sigmoid=True,
                     reduction='none',
                     loss_weight=0.5),
                 loss_bbox: ConfigType = dict(
                     type='mmrotate.RotatedIoULoss', mode='linear',
                     loss_weight=2.0),
                 loss_dfl=dict(
                     type='mmdet.DistributionFocalLoss',
                     reduction='mean',
                     loss_weight=1.5 / 4),
                 angle_version: str = 'le90',
                 use_hbbox_loss: bool = False,
                 angle_coder: ConfigType = dict(type='mmrotate.PseudoAngleCoder'),
                 loss_angle: OptConfigType = None,
                 deploy_mode=False,
                 train_cfg: OptConfigType = None,
                 infer_type: str = "one2one",
                 test_cfg: OptConfigType = None,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg=init_cfg)


        self.angle_version = angle_version
        self.angle_coder = TASK_UTILS.build(angle_coder)
        self.angle_out_dim = self.angle_coder.encode_size
        # 设置角度损失
        if loss_angle is not None:
            self.loss_angle = MODELS.build(loss_angle)
        else:
            self.loss_angle = None

        self.head_module = MODELS.build(head_module)
        self.num_classes = self.head_module.num_classes
        self.featmap_strides = self.head_module.featmap_strides
        self.num_levels = len(self.featmap_strides)

        self.loss_cls: nn.Module = MODELS.build(loss_cls)
        self.loss_bbox: nn.Module = MODELS.build(loss_bbox)

        self.prior_generator = TASK_UTILS.build(prior_generator)
        self.bbox_coder = TASK_UTILS.build(bbox_coder)
        self.num_base_priors = self.prior_generator.num_base_priors[0]

        self.featmap_sizes = [torch.empty(1)] * self.num_levels

        self.infer_type = infer_type
        self.one2many_train_cfg = train_cfg.get("one2many_assigner", None)
        self.one2one_train_cfg = train_cfg.get("one2one_assigner", None)
        self.test_cfg = test_cfg

        self.loss_dfl = MODELS.build(loss_dfl)
        # YOLOv8 doesn't need loss_obj
        self.loss_obj = None
        self.shape = None
        self.deploy_mode = deploy_mode
        self.special_init()

    def special_init(self):
        """Since YOLO series algorithms will inherit from YOLOv5Head, but
        different algorithms have special initialization process.

        The special_init function is designed to deal with this situation.
        """
        if self.one2many_train_cfg:
            self.one2many_assigner = TASK_UTILS.build(self.one2many_train_cfg)

            # Add common attributes to reduce calculation
            self.featmap_sizes_train = None
            self.num_level_priors = None
            self.flatten_priors_train = None
            self.stride_tensor = None
        
        if self.one2one_train_cfg:
            self.one2one_assigner = TASK_UTILS.build(self.one2one_train_cfg)

            # Add common attributes to reduce calculation
            self.featmap_sizes_train = None
            self.num_level_priors = None
            self.flatten_priors_train = None
            self.stride_tensor = None

    def forward(self, x: Tuple[Tensor]) -> Tuple[List]:
        """Forward features from the upstream network.

        Args:
            x (Tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.
        Returns:
            Tuple[List]: A tuple of multi-level classification scores, bbox
            predictions, and objectnesses.
        """

        one2many_result = self.head_module.forward_one2many(x)
        one2one_result = self.head_module.forward_one2one(x)

        return one2many_result, one2one_result
        

    def loss(self, x: Tuple[Tensor], batch_data_samples: Union[list,
                                                               dict]) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the features of the upstream network.

        Args:
            x (tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.
            batch_data_samples (List[:obj:`DetDataSample`], dict): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """

        x_one2many, x_one2one =  self.forward(x)

        if isinstance(batch_data_samples, list):
            losses = super().loss(x_one2many, batch_data_samples)
        else:
            one2many_outs = x_one2many
            one2one_outs = x_one2one
            # Fast version
            one2many_loss_inputs = one2many_outs + (batch_data_samples['bboxes_labels'], batch_data_samples['img_metas'])
            one2one_loss_inputs = one2one_outs + (batch_data_samples['bboxes_labels'], batch_data_samples['img_metas'])
            losses = self.loss_by_feat([one2many_loss_inputs, one2one_loss_inputs])

        return losses

    def loss_by_feat(
            self,
            all2one
            ) -> dict:
        one2many_loss_inputs = all2one[0]
        one2one_loss_inputs = all2one[1]

        losses = self.one2many_loss_by_feat(*one2many_loss_inputs)
        losses.update(self.one2one_loss_by_feat(*one2one_loss_inputs)) 
        return losses
        
    
    def one2many_loss_by_feat(
            self,
            cls_scores: Sequence[Tensor],
            bbox_preds: Sequence[Tensor],
            bbox_dist_preds: Sequence[Tensor],
            angle_preds: Sequence[Tensor],
            batch_gt_instances: Sequence[InstanceData],
            batch_img_metas: Sequence[dict],
            batch_gt_instances_ignore: OptInstanceList = None) -> dict:
        """Calculate the loss based on the features extracted by the detection
        head.

        Args:
            cls_scores (Sequence[Tensor]): Box scores for each scale level,
                each is a 4D-tensor, the channel number is
                num_priors * num_classes.
            bbox_preds (Sequence[Tensor]): Box energies / deltas for each scale
                level, each is a 4D-tensor, the channel number is
                num_priors * 4.
            bbox_dist_preds (Sequence[Tensor]): Box distribution logits for
                each scale level with shape (bs, reg_max + 1, H*W, 4).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.
        Returns:
            dict[str, Tensor]: A dictionary of losses.
        """
        # 获取批量大小
        num_imgs = len(batch_img_metas)

        # 1. 准备特征图大小和先验框
        current_featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]   # cls_scores: [[2, 15, 60, 60], [2, 15, 30, 30], [2, 15, 15, 15]] -> [(60, 60), (30, 30), (15, 15)]
        if current_featmap_sizes != self.featmap_sizes_train:
            self.featmap_sizes_train = current_featmap_sizes
            # 生成带有步长信息的网格先验框：[[x1, y1, stride, stride],[x2, y2, stride, stride],..] 先验点在输入图像上的坐标（相对于原图）， 该特征图的下采样倍数（如8, 16, 32）
            mlvl_priors_with_stride = self.prior_generator.grid_priors(
                self.featmap_sizes_train,
                dtype=cls_scores[0].dtype,
                device=cls_scores[0].device,
                with_stride=True)
            # 获取各尺度先验数量
            self.num_level_priors = [len(n) for n in mlvl_priors_with_stride]
            # 展平所有先验 [4725, 4]
            self.flatten_priors_train = torch.cat(mlvl_priors_with_stride, dim=0)  # [total_anchors, 4]
            # 提取步长信息 [4725, 1]
            self.stride_tensor = self.flatten_priors_train[..., [2]]  # [total_anchors, 1]

        # 2. 处理真实标注（旋转框格式xywha），gt_info： [batch, 每张图最大标注数量 不足则使用0填充到最大标注数量, xywha]
        gt_info = gt_instances_preprocess(batch_gt_instances, num_imgs)
        gt_labels = gt_info[:, :, :1]  # [bs, max_gt, 1]
        gt_bboxes = gt_info[:, :, 1:]  # [bs, max_gt, 5] xywha格式
        # 创建标记掩码，1代表真实标注，0代表padding的
        pad_bbox_flag = (gt_bboxes.sum(-1, keepdim=True) > 0).float()

        # 3. 展平所有预测
        # 分类分数 [bs, total_anchors, num_classes]
        flatten_cls_preds = torch.cat([
            cls_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.num_classes)
            for cls_pred in cls_scores
        ], dim=1)  

        # tblr预测（乘以步长） [bs, total_anchors, 4]
        flatten_tblrs = torch.cat([
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ], dim=1)
        flatten_tblrs = flatten_tblrs * self.stride_tensor.unsqueeze(0)  # [bs, total_anchors, 4]

        # 角度预测并解码 [bs, total_anchors, angle_out_dim]
        flatten_angles = torch.cat([
            angle_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.angle_out_dim)
            for angle_pred in angle_preds
        ], dim=1)
        flatten_decoded_angle = self.angle_coder.decode(flatten_angles, keepdim=True)  # [bs, total_anchors, 1]

        # 拼接tblr和角度，得到完整的预测参数
        flatten_tblra = torch.cat([flatten_tblrs, flatten_decoded_angle], dim=-1)  # [bs, total_anchors, 5]
        
        # 解码为旋转框 xywha格式
        flatten_rbboxes = distance2obb(
            self.flatten_priors_train[..., :2].unsqueeze(0),  # [1, total_anchors, 2]
            flatten_tblra,  # [bs, total_anchors, 5]
            angle_version=self.angle_version)  # [bs, total_anchors, 5]

        # DFL预测 [bs, total_anchors, reg_max*4]
        flatten_dist_preds = torch.cat([
            dist_pred.reshape(num_imgs, -1, self.head_module.reg_max * 4)
            for dist_pred in bbox_dist_preds
        ], dim=1)

        # 4. 标签分配（使用旋转框分配器）
        assigned_result = self.one2many_assigner(
            flatten_rbboxes.detach(),
            flatten_cls_preds.detach().sigmoid(),
            self.flatten_priors_train,
            gt_labels,
            gt_bboxes,
            pad_bbox_flag)

        # 从assigned_result获取结果
        labels = assigned_result['assigned_labels']  # 类别 [bs, total_anchors]
        label_weights = assigned_result['assigned_labels_weights']  # 权重，通常用于平衡正负样本 [bs, total_anchors]
        assigned_bboxes = assigned_result['assigned_bboxes']  # [bs, total_anchors, 5]
        assign_metrics = assigned_result['assign_metrics']  # 先验框与其分配的目标之间的匹配质量分数 [bs, total_anchors]

        # 计算正样本掩码 - 这里labels >= 0 表示是正样本（包括0到num_classes-1）
        # 注意：背景类是num_classes，所以正样本是labels >= 0 且 labels < num_classes
        fg_mask_pre_prior = (labels >= 0) & (labels < self.num_classes)  # [bs, total_anchors]

        # 展平便于处理
        batch_size, num_anchors = labels.shape
        labels_flat = labels.reshape(-1)
        label_weights_flat = label_weights.reshape(-1)
        assigned_bboxes_flat = assigned_bboxes.reshape(-1, 5)
        assign_metrics_flat = assign_metrics.reshape(-1)
        fg_mask_flat = fg_mask_pre_prior.reshape(-1)

        # 计算正样本数量
        num_pos = fg_mask_flat.sum().item()
        avg_factor = reduce_mean(assign_metrics.sum()).clamp_(min=1).item()

        # 5. 分类损失
        flatten_cls_preds_flat = flatten_cls_preds.reshape(-1, self.num_classes)
        
        # 创建伪scores矩阵用于分类损失
        pseudo_scores = torch.zeros_like(flatten_cls_preds_flat)
        
        # 只对正样本设置分数
        pos_indices = torch.where(fg_mask_flat)[0]
        for idx in pos_indices:
            label = labels_flat[idx].item()
            if 0 <= label < self.num_classes:
                pseudo_scores[idx, label] = assign_metrics_flat[idx]
        
        # 计算交叉熵损失
        loss_cls = self.loss_cls(flatten_cls_preds_flat, pseudo_scores).sum()
        loss_cls /= avg_factor

        # 6. 边界框和角度损失
        if num_pos > 0:
            # 选择正样本的索引
            pos_inds = torch.where(fg_mask_flat)[0]  # [num_pos]
            
            # 获取正样本的预测和目标
            pred_rbboxes_pos = flatten_rbboxes.reshape(-1, 5)[pos_inds]  # [num_pos, 5]
            assigned_rbboxes_pos = assigned_bboxes_flat[pos_inds]  # [num_pos, 5]
            
            # 获取正样本的先验框priors和步长stride
            anchor_inds = pos_inds % num_anchors  # [num_pos]
            priors_pos = self.flatten_priors_train[anchor_inds]  # [num_pos, 4]
            stride_pos = self.stride_tensor[anchor_inds]  # [num_pos, 1]
            
            # 获取bbox weight
            bbox_weight = assign_metrics_flat[pos_inds]
            # bbox_weight = assign_metrics_flat[pos_inds].unsqueeze(-1)  # [num_pos, 1]
            # bbox_weight = bbox_weight.expand(-1, 5)  # [num_pos, 5]
            
            # 旋转框损失
            loss_bbox = self.loss_bbox(
                pred_rbboxes_pos,
                assigned_rbboxes_pos,
                weight=bbox_weight,
                avg_factor=avg_factor)

            # 可选的独立角度损失
            if self.loss_angle is not None:
                angle_targets = self.angle_coder.encode(
                    assigned_rbboxes_pos[:, 4:5])  # [num_pos, 1] -> [num_pos, angle_out_dim]
                angle_preds_pos = flatten_angles.reshape(-1, self.angle_out_dim)[pos_inds]  # [num_pos, angle_out_dim]
                angle_weight = assign_metrics_flat[pos_inds].unsqueeze(-1)  # [num_pos, 1]
                if self.angle_out_dim > 1:
                    angle_weight = angle_weight.expand(-1, self.angle_out_dim)  # [num_pos, angle_out_dim]
                loss_angle = self.loss_angle(
                    angle_preds_pos,
                    angle_targets,
                    weight=angle_weight,
                    avg_factor=avg_factor)
            else:
                loss_angle = pred_rbboxes_pos.sum() * 0

            # DFL损失
            pred_dist_pos = flatten_dist_preds.reshape(-1, self.head_module.reg_max * 4)[pos_inds]  # [num_pos, reg_max*4]
            
            # 提取xywh部分
            # assigned_bboxes_xywh = assigned_rbboxes_pos[..., :4]  # [num_pos, 4]
            
            # # 创建包含角度信息的完整bbox（角度设为0）
            # assigned_bboxes_with_angle = torch.cat([
            #     assigned_bboxes_xywh,
            #     torch.zeros_like(assigned_bboxes_xywh[..., :1])
            # ], dim=-1)  # [num_pos, 5]
            
            # 编码为tblr格式用于DFL
            assigned_ltrb = self.bbox_coder.encode(
                priors_pos[..., :2],  # [num_pos, 2]
                assigned_rbboxes_pos / stride_pos,  # [num_pos, 5]
                max_dis=self.head_module.reg_max - 1,
                eps=0.01)  # 期望输出 [num_pos, 4]
            
            # 检查assigned_ltrb的实际形状
            # print(f"assigned_ltrb shape: {assigned_ltrb.shape}")
            
            # 确保assigned_ltrb是4维的
            if assigned_ltrb.shape[-1] != 4:
                # 如果输出是5维，只取前4维
                assigned_ltrb = assigned_ltrb[..., :4]
            
            # 重塑为DFL需要的格式
            pred_dist_pos_reshaped = pred_dist_pos.reshape(-1, self.head_module.reg_max)  # [num_pos*4, reg_max]
            assigned_ltrb_reshaped = assigned_ltrb.reshape(-1)  # [num_pos*4]
            
            # DFL的weight
            dfl_weight = assign_metrics_flat[pos_inds].unsqueeze(-1)  # [num_pos, 1]
            dfl_weight = dfl_weight.expand(-1, 4).reshape(-1)  # [num_pos*4]
            
            # 调试信息
            # print(f"num_pos: {num_pos}")
            # print(f"pred_dist_pos_reshaped shape: {pred_dist_pos_reshaped.shape}")
            # print(f"assigned_ltrb_reshaped shape: {assigned_ltrb_reshaped.shape}")
            # print(f"dfl_weight shape: {dfl_weight.shape}")
            
            # 确保形状匹配
            assert pred_dist_pos_reshaped.shape[0] == assigned_ltrb_reshaped.shape[0], \
                f"Shape mismatch: {pred_dist_pos_reshaped.shape} vs {assigned_ltrb_reshaped.shape}"
            assert pred_dist_pos_reshaped.shape[0] == dfl_weight.shape[0], \
                f"Weight shape mismatch: {pred_dist_pos_reshaped.shape} vs {dfl_weight.shape}"
            
            loss_dfl = self.loss_dfl(
                pred_dist_pos_reshaped,
                assigned_ltrb_reshaped,
                weight=dfl_weight,
                avg_factor=avg_factor)
        else:
            loss_bbox = flatten_rbboxes.sum() * 0
            loss_angle = flatten_angles.sum() * 0
            loss_dfl = flatten_dist_preds.sum() * 0

        _, world_size = get_dist_info()

        # 7. 返回损失字典
        loss_dict = dict(
            one2many_loss_cls=loss_cls * num_imgs * world_size,
            one2many_loss_bbox=loss_bbox * num_imgs * world_size,
            one2many_loss_dfl=loss_dfl * num_imgs * world_size)
        
        if self.loss_angle is not None:
            loss_dict['one2many_loss_angle'] = loss_angle * num_imgs * world_size

        return loss_dict
    
    def one2one_loss_by_feat(
            self,
            cls_scores: Sequence[Tensor],
            bbox_preds: Sequence[Tensor],
            bbox_dist_preds: Sequence[Tensor],
            angle_preds: Sequence[Tensor],
            batch_gt_instances: Sequence[InstanceData],
            batch_img_metas: Sequence[dict],
            batch_gt_instances_ignore: OptInstanceList = None) -> dict:
        """Calculate the loss based on the features extracted by the detection
        head.

        Args:
            cls_scores (Sequence[Tensor]): Box scores for each scale level,
                each is a 4D-tensor, the channel number is
                num_priors * num_classes.
            bbox_preds (Sequence[Tensor]): Box energies / deltas for each scale
                level, each is a 4D-tensor, the channel number is
                num_priors * 4.
            bbox_dist_preds (Sequence[Tensor]): Box distribution logits for
                each scale level with shape (bs, reg_max + 1, H*W, 4).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.
        Returns:
            dict[str, Tensor]: A dictionary of losses.
        """
        num_imgs = len(batch_img_metas)
        device = cls_scores[0].device

        # 1. 准备特征图大小和先验框
        current_featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]
        if current_featmap_sizes != self.featmap_sizes_train:
            self.featmap_sizes_train = current_featmap_sizes
            mlvl_priors_with_stride = self.prior_generator.grid_priors(
                self.featmap_sizes_train,
                dtype=cls_scores[0].dtype,
                device=device,
                with_stride=True)
            self.num_level_priors = [len(n) for n in mlvl_priors_with_stride]
            self.flatten_priors_train = torch.cat(mlvl_priors_with_stride, dim=0)  # [total_anchors, 4]
            self.stride_tensor = self.flatten_priors_train[..., [2]]  # [total_anchors, 1]

        # 2. 处理真实标注（旋转框格式xywha）
        gt_info = gt_instances_preprocess(batch_gt_instances, num_imgs)
        gt_labels = gt_info[:, :, :1]  # [bs, max_gt, 1]
        gt_bboxes = gt_info[:, :, 1:]  # [bs, max_gt, 5] xywha格式
        pad_bbox_flag = (gt_bboxes.sum(-1, keepdim=True) > 0).float()

        # 3. 展平所有预测
        # 分类分数
        flatten_cls_preds = torch.cat([
            cls_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.num_classes)
            for cls_pred in cls_scores
        ], dim=1)  # [bs, total_anchors, num_classes]

        # tblr预测（乘以步长）
        flatten_tblrs = torch.cat([
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ], dim=1)  # [bs, total_anchors, 4]
        flatten_tblrs = flatten_tblrs * self.stride_tensor.unsqueeze(0)  # [bs, total_anchors, 4]

        # 角度预测并解码
        flatten_angles = torch.cat([
            angle_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.angle_out_dim)
            for angle_pred in angle_preds
        ], dim=1)  # [bs, total_anchors, angle_out_dim]
        flatten_decoded_angle = self.angle_coder.decode(flatten_angles, keepdim=True)  # [bs, total_anchors, 1]

        # 拼接tblr和角度，得到完整的预测参数
        flatten_tblra = torch.cat([flatten_tblrs, flatten_decoded_angle], dim=-1)  # [bs, total_anchors, 5]
        
        # 解码为旋转框（xywha格式）
        flatten_rbboxes = distance2obb(
            self.flatten_priors_train[..., :2].unsqueeze(0),  # [1, total_anchors, 2]
            flatten_tblra,  # [bs, total_anchors, 5]
            angle_version=self.angle_version)  # [bs, total_anchors, 5]

        # DFL预测
        flatten_dist_preds = torch.cat([
            dist_pred.reshape(num_imgs, -1, self.head_module.reg_max * 4)
            for dist_pred in bbox_dist_preds
        ], dim=1)  # [bs, total_anchors, reg_max*4]

        # 4. 标签分配（使用one2one分配器）
        assigned_result = self.one2one_assigner(
            flatten_rbboxes.detach(),
            flatten_cls_preds.detach().sigmoid(),
            self.flatten_priors_train,
            gt_labels,
            gt_bboxes,
            pad_bbox_flag)

        # 从assigned_result获取结果
        labels = assigned_result['assigned_labels']  # [bs, total_anchors]
        label_weights = assigned_result['assigned_labels_weights']  # [bs, total_anchors]
        assigned_bboxes = assigned_result['assigned_bboxes']  # [bs, total_anchors, 5]
        assign_metrics = assigned_result['assign_metrics']  # [bs, total_anchors]

        # 计算正样本掩码
        fg_mask_pre_prior = (labels >= 0) & (labels < self.num_classes)  # [bs, total_anchors]

        # 展平便于处理
        batch_size, num_anchors = labels.shape
        labels_flat = labels.reshape(-1)
        label_weights_flat = label_weights.reshape(-1)
        assigned_bboxes_flat = assigned_bboxes.reshape(-1, 5)
        assign_metrics_flat = assign_metrics.reshape(-1)
        fg_mask_flat = fg_mask_pre_prior.reshape(-1)

        # 计算正样本数量
        num_pos = fg_mask_flat.sum().item()
        avg_factor = reduce_mean(assign_metrics.sum()).clamp_(min=1).item()

        # 5. 分类损失
        flatten_cls_preds_flat = flatten_cls_preds.reshape(-1, self.num_classes)
        
        # 创建伪scores矩阵用于分类损失
        pseudo_scores = torch.zeros_like(flatten_cls_preds_flat)
        pos_indices = torch.where(fg_mask_flat)[0]
        for idx in pos_indices:
            label = labels_flat[idx].item()
            if 0 <= label < self.num_classes:
                pseudo_scores[idx, label] = assign_metrics_flat[idx]
        
        loss_cls = self.loss_cls(flatten_cls_preds_flat, pseudo_scores).sum()
        loss_cls /= avg_factor

        # 6. 边界框和角度损失
        if num_pos > 0:
            # 选择正样本的索引
            pos_inds = torch.where(fg_mask_flat)[0]  # [num_pos]
            
            # 获取正样本的预测和目标
            pred_rbboxes_pos = flatten_rbboxes.reshape(-1, 5)[pos_inds]  # [num_pos, 5]
            assigned_rbboxes_pos = assigned_bboxes_flat[pos_inds]  # [num_pos, 5]
            
            # 获取正样本的priors和stride
            anchor_inds = pos_inds % num_anchors  # [num_pos]
            priors_pos = self.flatten_priors_train[anchor_inds]  # [num_pos, 4]
            stride_pos = self.stride_tensor[anchor_inds]  # [num_pos, 1]
            
            # 获取bbox weight
            bbox_weight = assign_metrics_flat[pos_inds].unsqueeze(-1)  # [num_pos, 1]
            bbox_weight = bbox_weight.expand(-1, 5)  # [num_pos, 5]
            
            # 旋转框损失
            loss_bbox = self.loss_bbox(
                pred_rbboxes_pos,
                assigned_rbboxes_pos,
                weight=bbox_weight,
                avg_factor=avg_factor)

            # 可选的独立角度损失
            if self.loss_angle is not None:
                angle_targets = self.angle_coder.encode(
                    assigned_rbboxes_pos[:, 4:5])
                angle_preds_pos = flatten_angles.reshape(-1, self.angle_out_dim)[pos_inds]
                angle_weight = assign_metrics_flat[pos_inds].unsqueeze(-1)
                if self.angle_out_dim > 1:
                    angle_weight = angle_weight.expand(-1, self.angle_out_dim)
                loss_angle = self.loss_angle(
                    angle_preds_pos,
                    angle_targets,
                    weight=angle_weight,
                    avg_factor=avg_factor)
            else:
                loss_angle = pred_rbboxes_pos.sum() * 0

            # DFL损失
            pred_dist_pos = flatten_dist_preds.reshape(-1, self.head_module.reg_max * 4)[pos_inds]  # [num_pos, reg_max*4]
            
            # assigned_bboxes_xywh = assigned_rbboxes_pos[..., :4]  # [num_pos, 4]
            
            # assigned_bboxes_with_angle = torch.cat([
            #     assigned_bboxes_xywh,
            #     torch.zeros_like(assigned_bboxes_xywh[..., :1])
            # ], dim=-1)  # [num_pos, 5]
            
            assigned_ltrb = self.bbox_coder.encode(
                priors_pos[..., :2],  # [num_pos, 2]
                assigned_rbboxes_pos / stride_pos,  # [num_pos, 5]
                max_dis=self.head_module.reg_max - 1,
                eps=0.01)
            
            # 确保assigned_ltrb是4维的
            if assigned_ltrb.shape[-1] != 4:
                assigned_ltrb = assigned_ltrb[..., :4]
            
            # 重塑为DFL需要的格式
            pred_dist_pos_reshaped = pred_dist_pos.reshape(-1, self.head_module.reg_max)  # [num_pos*4, reg_max]
            assigned_ltrb_reshaped = assigned_ltrb.reshape(-1)  # [num_pos*4]
            dfl_weight = assign_metrics_flat[pos_inds].unsqueeze(-1).expand(-1, 4).reshape(-1)  # [num_pos*4]
            
            loss_dfl = self.loss_dfl(
                pred_dist_pos_reshaped,
                assigned_ltrb_reshaped,
                weight=dfl_weight,
                avg_factor=avg_factor)
        else:
            loss_bbox = flatten_rbboxes.sum() * 0
            loss_angle = flatten_angles.sum() * 0
            loss_dfl = flatten_dist_preds.sum() * 0

        _, world_size = get_dist_info()

        # 7. 返回损失字典
        loss_dict = dict(
            one2one_loss_cls=loss_cls * num_imgs * world_size,
            one2one_loss_bbox=loss_bbox * num_imgs * world_size,
            one2one_loss_dfl=loss_dfl * num_imgs * world_size)
        
        if self.loss_angle is not None:
            loss_dict['one2one_loss_angle'] = loss_angle * num_imgs * world_size

        return loss_dict

    def predict(self,
                x: Tuple[Tensor],
                batch_data_samples: SampleList,
                rescale: bool = False) -> InstanceList:
        """Perform forward propagation of the detection head and predict
        detection results on the features of the upstream network.

        Args:
            x (tuple[Tensor]): Multi-level features from the
                upstream network, each is a 4D-tensor.
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool, optional): Whether to rescale the results.
                Defaults to False.

        Returns:
            list[obj:`InstanceData`]: Detection results of each image
            after the post process.
        """

        x_one2many, x_one2one = self.forward(x)
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]
    
        if self.infer_type == "one2one":
            outs = x_one2one
            predictions = self.predict_by_feat(*outs,
                                               batch_img_metas=batch_img_metas,
                                               rescale=rescale,
                                               with_nms=self.test_cfg.get("one2one_withnms", False))
        elif self.infer_type == "one2many":
            outs = x_one2many
            predictions = self.predict_by_feat(*outs,
                                               batch_img_metas=batch_img_metas,
                                               rescale=rescale,
                                               with_nms=self.test_cfg.get("one2many_withnms", False))
        else:
            raise Exception("unsupported infer type")

        
        return predictions

    def predict_by_feat(self,
                        cls_scores: List[Tensor],
                        bbox_preds: List[Tensor],
                        angle_preds: List[Tensor],
                        objectnesses: Optional[List[Tensor]] = None,
                        batch_img_metas: Optional[List[dict]] = None,
                        cfg: Optional[ConfigDict] = None,
                        rescale: bool = True,
                        with_nms: bool = False) -> List[InstanceData]:
        """Transform a batch of output features extracted by the head into
        bbox results.
        Args:
            cls_scores (list[Tensor]): Classification scores for all
                scale levels, each is a 4D-tensor, has shape
                (batch_size, num_priors * num_classes, H, W).
            bbox_preds (list[Tensor]): Box energies / deltas for all
                scale levels, each is a 4D-tensor, has shape
                (batch_size, num_priors * 4, H, W).
            objectnesses (list[Tensor], Optional): Score factor for
                all scale level, each is a 4D-tensor, has shape
                (batch_size, 1, H, W).
            batch_img_metas (list[dict], Optional): Batch image meta info.
                Defaults to None.
            cfg (ConfigDict, optional): Test / postprocessing
                configuration, if None, test_cfg would be used.
                Defaults to None.
            rescale (bool): If True, return boxes in original image space.
                Defaults to False.
            with_nms (bool): If True, do nms before return boxes.
                Defaults to True.

        Returns:
            list[:obj:`InstanceData`]: Object detection results of each image
            after the post process. Each item usually contains following keys.

            - scores (Tensor): Classification scores, has a shape
              (num_instance, )
            - labels (Tensor): Labels of bboxes, has a shape
              (num_instances, ).
            - bboxes (Tensor): Has a shape (num_instances, 4),
              the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        assert len(cls_scores) == len(bbox_preds) == len(angle_preds)

        # 部署直接返回原始张量，跳过后处理
        if self.deploy_mode:
            # 处理多尺度特征
            num_imgs = cls_scores[0].shape[0]
            featmap_sizes = [score.shape[2:] for score in cls_scores]
            
            # 生成先验框
            mlvl_priors = self.prior_generator.grid_priors(
                featmap_sizes, dtype=cls_scores[0].dtype, device=cls_scores[0].device)
            flatten_priors = torch.cat(mlvl_priors)
            
            # 计算步长
            mlvl_strides = []
            for featmap_size, stride in zip(featmap_sizes, self.featmap_strides):
                mlvl_strides.append(
                    flatten_priors.new_full(
                        (featmap_size.numel() * self.num_base_priors,), stride))
            flatten_stride = torch.cat(mlvl_strides)
            
            # 展平所有预测
            flatten_cls = []
            flatten_bbox = []
            flatten_angle = []
            
            for cls, bbox, angle in zip(cls_scores, bbox_preds, angle_preds):
                flatten_cls.append(
                    cls.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.num_classes))
                flatten_bbox.append(
                    bbox.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4))
                flatten_angle.append(
                    angle.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.angle_out_dim))
            
            flatten_cls = torch.cat(flatten_cls, dim=1).sigmoid()
            flatten_bbox = torch.cat(flatten_bbox, dim=1)
            flatten_angle = torch.cat(flatten_angle, dim=1)
            
            # 解码角度
            flatten_angle = self.angle_coder.decode(flatten_angle, keepdim=True)
            
            # 拼接成5维输入
            flatten_rbbox_preds = torch.cat([flatten_bbox, flatten_angle], dim=-1)
            
            # 解码旋转框
            bboxes = self.bbox_coder.decode(
                flatten_priors[None], flatten_rbbox_preds, flatten_stride)
            
            # 获取最高分数和标签， labels：[batch_size, num_dets]
            scores, labels = flatten_cls.max(dim=-1)

            # 拼接成 [batch, num_dets, 6] 格式 (x,y,w,h,angle,score)
            batch_dets = torch.cat([bboxes, scores.unsqueeze(-1)], dim=-1)  # [batch, num_dets, 6]
            
            # 部署模式：返回原始张量
            return batch_dets, labels  # 返回两个张量
    

        # ========== 正常推理代码 ==========
        if objectnesses is None:
            with_objectnesses = False
        else:
            with_objectnesses = True
            assert len(cls_scores) == len(objectnesses)

        cfg = self.test_cfg if cfg is None else cfg
        cfg = copy.deepcopy(cfg)

        multi_label = cfg.multi_label
        multi_label &= self.num_classes > 1
        cfg.multi_label = multi_label

        # 是否在解码时使用角度
        decode_with_angle = cfg.get('decode_with_angle', True)

        num_imgs = len(batch_img_metas)
        featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]

        # 生成先验框
        if featmap_sizes != self.featmap_sizes:
            self.mlvl_priors = self.prior_generator.grid_priors(
                featmap_sizes,
                dtype=cls_scores[0].dtype,
                device=cls_scores[0].device)
            self.featmap_sizes = featmap_sizes
        flatten_priors = torch.cat(self.mlvl_priors)

        # 计算步长
        mlvl_strides = [
            flatten_priors.new_full(
                (featmap_size.numel() * self.num_base_priors, ), stride) for
            featmap_size, stride in zip(featmap_sizes, self.featmap_strides)
        ]
        flatten_stride = torch.cat(mlvl_strides)

        # 展平所有预测
        flatten_cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.num_classes)
            for cls_score in cls_scores
        ]
        flatten_bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ]
        flatten_angle_preds = [
            angle_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.angle_out_dim)
            for angle_pred in angle_preds
        ]

        flatten_cls_scores = torch.cat(flatten_cls_scores, dim=1).sigmoid()
        flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=1)
        flatten_angle_preds = torch.cat(flatten_angle_preds, dim=1)
        flatten_angle_preds = self.angle_coder.decode(flatten_angle_preds, keepdim=True)

        # 根据配置解码旋转框
        if decode_with_angle:
            # 直接解码为旋转框
            flatten_rbbox_preds = torch.cat([flatten_bbox_preds, flatten_angle_preds], dim=-1)
            flatten_decoded_bboxes = self.bbox_coder.decode(
                flatten_priors[None], flatten_rbbox_preds, flatten_stride)
        else:
            # 先解码水平框，再拼接角度
            flatten_decoded_hbboxes = self.bbox_coder.decode(
                flatten_priors[None], flatten_bbox_preds, flatten_stride)
            # 转换为xywh格式
            flatten_decoded_hbboxes = torch.cat([
                (flatten_decoded_hbboxes[..., :2] + flatten_decoded_hbboxes[..., 2:]) / 2,  # cx,cy
                flatten_decoded_hbboxes[..., 2:] - flatten_decoded_hbboxes[..., :2]  # w,h
            ], dim=-1)
            flatten_decoded_bboxes = torch.cat(
                [flatten_decoded_hbboxes, flatten_angle_preds], dim=-1)

        # 处理objectness
        if with_objectnesses:
            flatten_objectness = [
                objectness.permute(0, 2, 3, 1).reshape(num_imgs, -1)
                for objectness in objectnesses
            ]
            flatten_objectness = torch.cat(flatten_objectness, dim=1).sigmoid()
        else:
            flatten_objectness = [None for _ in range(num_imgs)]

        # 后处理每个图像
        results_list = []
        for i, (bboxes, scores, objectness, img_meta) in enumerate(
                zip(flatten_decoded_bboxes, flatten_cls_scores,
                    flatten_objectness, batch_img_metas)):
            
            ori_shape = img_meta['ori_shape']
            scale_factor = img_meta['scale_factor']
            pad_param = img_meta.get('pad_param', None)

            # 应用objectness
            if objectness is not None:
                scores *= objectness[:, None]

            # 过滤低分样本
            score_thr = cfg.get('score_thr', 0.1)
            valid_mask = scores.max(dim=1)[0] > score_thr
            if not valid_mask.any():
                empty_results = InstanceData()
                # 使用RotatedBoxes包装旋转框
                from mmrotate.structures import RotatedBoxes
                empty_results.bboxes = RotatedBoxes(bboxes.new_zeros(0, 5))
                empty_results.scores = scores.new_zeros(0)
                empty_results.labels = scores.new_zeros(0, dtype=torch.long)
                results_list.append(empty_results)
                continue

            bboxes = bboxes[valid_mask]
            scores = scores[valid_mask]

            # NMS预筛选
            nms_pre = cfg.get('nms_pre', 30000)
            if nms_pre > 0 and len(scores) > nms_pre:
                max_scores = scores.max(dim=1)[0]
                _, topk_inds = max_scores.topk(nms_pre)
                bboxes = bboxes[topk_inds]
                scores = scores[topk_inds]

            # 获取每个box的最高分数和对应标签
            max_scores, labels = scores.max(dim=1)

            # 创建结果对象
            from mmrotate.structures import RotatedBoxes
            results = InstanceData(
                scores=max_scores,
                labels=labels,
                bboxes=RotatedBoxes(bboxes))

            # 缩放到原图尺寸
            if rescale:
                if pad_param is not None:
                    # 对旋转框进行平移（xy部分）
                    results.bboxes.tensor[:, :2] -= results.bboxes.tensor.new_tensor(
                        [pad_param[2], pad_param[0]])
                
                # 对旋转框进行缩放
                results.bboxes.tensor[:, :4] /= results.bboxes.tensor.new_tensor(
                    scale_factor).repeat((1, 2))
                # 角度保持不变

            # 应用NMS
            if with_nms:
                results = self._bbox_post_process(
                    results=results,
                    cfg=cfg,
                    rescale=False,
                    with_nms=True,
                    img_meta=img_meta)
            
            # 对xy部分进行边界裁剪
            results.bboxes.tensor[:, 0].clamp_(0, ori_shape[1])
            results.bboxes.tensor[:, 1].clamp_(0, ori_shape[0])

            results_list.append(results)
        
        return results_list


    def _convert_gt_to_norm_format(self,
                                   batch_gt_instances: Sequence[InstanceData],
                                   batch_img_metas: Sequence[dict]) -> Tensor:
        if isinstance(batch_gt_instances, torch.Tensor):
            # fast version
            img_shape = batch_img_metas[0]['batch_input_shape']
            gt_bboxes_xyxy = batch_gt_instances[:, 2:]
            xy1, xy2 = gt_bboxes_xyxy.split((2, 2), dim=-1)
            gt_bboxes_xywh = torch.cat([(xy2 + xy1) / 2, (xy2 - xy1)], dim=-1)
            gt_bboxes_xywh[:, 1::2] /= img_shape[0]
            gt_bboxes_xywh[:, 0::2] /= img_shape[1]
            batch_gt_instances[:, 2:] = gt_bboxes_xywh

            # (num_base_priors, num_bboxes, 6)
            batch_targets_normed = batch_gt_instances.repeat(
                self.num_base_priors, 1, 1)
        else:
            batch_target_list = []
            # Convert xyxy bbox to yolo format.
            for i, gt_instances in enumerate(batch_gt_instances):
                img_shape = batch_img_metas[i]['batch_input_shape']
                bboxes = gt_instances.bboxes
                labels = gt_instances.labels

                xy1, xy2 = bboxes.split((2, 2), dim=-1)
                bboxes = torch.cat([(xy2 + xy1) / 2, (xy2 - xy1)], dim=-1)
                # normalized to 0-1
                bboxes[:, 1::2] /= img_shape[0]
                bboxes[:, 0::2] /= img_shape[1]

                index = bboxes.new_full((len(bboxes), 1), i)
                # (batch_idx, label, normed_bbox)
                target = torch.cat((index, labels[:, None].float(), bboxes),
                                   dim=1)
                batch_target_list.append(target)

            # (num_base_priors, num_bboxes, 6)
            batch_targets_normed = torch.cat(
                batch_target_list, dim=0).repeat(self.num_base_priors, 1, 1)

        # (num_base_priors, num_bboxes, 1)
        batch_targets_prior_inds = self.prior_inds.repeat(
            1, batch_targets_normed.shape[1])[..., None]
        # (num_base_priors, num_bboxes, 7)
        # (img_ind, labels, bbox_cx, bbox_cy, bbox_w, bbox_h, prior_ind)
        batch_targets_normed = torch.cat(
            (batch_targets_normed, batch_targets_prior_inds), 2)
        return batch_targets_normed

    def _decode_bbox_to_xywh(self, bbox_pred, priors_base_sizes) -> Tensor:
        bbox_pred = bbox_pred.sigmoid()
        pred_xy = bbox_pred[:, :2] * 2 - 0.5
        pred_wh = (bbox_pred[:, 2:] * 2)**2 * priors_base_sizes
        decoded_bbox_pred = torch.cat((pred_xy, pred_wh), dim=-1)
        return decoded_bbox_pred
