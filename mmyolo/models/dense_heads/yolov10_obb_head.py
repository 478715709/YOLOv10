# Copyright (c) OpenMMLab. All rights reserved.
"""
YOLOv10 OBB Head implementation using ultralytics OBB module.
"""
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from mmdet.structures.bbox import distance2bbox
from mmdet.utils import (ConfigType, InstanceList, OptConfigType,
                         OptInstanceList, OptMultiConfig)
from mmengine.config import ConfigDict
from mmengine.model import BaseModule, bias_init_with_prob, normal_init
from mmengine.structures import InstanceData
from torch import Tensor

from mmyolo.registry import MODELS
from .rtmdet_rotated_head import RTMDetRotatedHead
from .rtmdet_head import RTMDetHead, RTMDetSepBNHeadModule


# Try to import ultralytics OBB
try:
    # Add ultralytics path to sys.path if needed
    ultralytics_path = Path(r'./ultralytics-8.3.189')
    if str(ultralytics_path) not in sys.path:
        sys.path.insert(0, str(ultralytics_path))
    
    from ultralytics.nn.modules.head import OBB
    from ultralytics.nn.modules.conv import Conv
    ULTRALYTICS_AVAILABLE = True
except ImportError as e:
    OBB = None
    Conv = None
    ULTRALYTICS_AVAILABLE = False
    warnings.warn(f'Failed to import ultralytics OBB: {e}. '
                  'Please install ultralytics or set correct path.')


@MODELS.register_module()
class YOLOv10OBBHeadModule(BaseModule):
    """YOLOv10 OBB Head Module using ultralytics OBB implementation.
    
    This module wraps the ultralytics OBB head to be compatible with mmyolo
    framework. It outputs cls_scores, bbox_preds, and angle_preds in the format
    expected by mmyolo.
    
    Args:
        num_classes (int): Number of categories excluding the background
            category.
        in_channels (int or Sequence[int]): Number of channels in the input
            feature map. If it is a sequence, it must have the same length
            as featmap_strides.
        widen_factor (float): Width multiplier, multiply number of channels
            in each layer by this amount. Defaults to 1.0.
        num_base_priors (int): The number of priors (points) at a point
            on the feature grid. Defaults to 1.
        featmap_strides (Sequence[int]): Downsample factor of each feature map.
            Defaults to (8, 16, 32).
        reg_max (int): Maximum value for DFL (Distribution Focal Loss).
            Defaults to 16.
        ne (int): Number of extra parameters for angle prediction.
            Defaults to 1.
        init_cfg (:obj:`ConfigDict` or list[:obj:`ConfigDict`] or dict or
            list[dict], optional): Initialization config dict.
            Defaults to None.
    """
    
    def __init__(
        self,
        num_classes: int,
        in_channels: int,
        widen_factor: float = 1.0,
        num_base_priors: int = 1,
        featmap_strides: Sequence[int] = (8, 16, 32),
        reg_max: int = 16,
        ne: int = 1,
        init_cfg: Optional[dict] = None,
        **kwargs,  # Accept additional arguments to ignore unsupported params
    ):
        super().__init__(init_cfg=init_cfg)
        
        # Ignore unsupported parameters that might come from base config
        # (e.g., stacked_convs, feat_channels, norm_cfg, act_cfg, share_conv, pred_kernel_size)
        if kwargs:
            unsupported = [k for k in kwargs.keys() if k not in [
                'stacked_convs', 'feat_channels', 'norm_cfg', 'act_cfg', 
                'share_conv', 'pred_kernel_size', 'angle_out_dim'
            ]]
            if unsupported:
                warnings.warn(
                    f'YOLOv10OBBHeadModule received unsupported arguments: {unsupported}. '
                    'These will be ignored.')
        
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError(
                'ultralytics OBB is not available. '
                'Please install ultralytics or set correct path.')
        
        self.num_classes = num_classes
        self.num_base_priors = num_base_priors
        self.featmap_strides = featmap_strides
        self.num_levels = len(featmap_strides)
        self.reg_max = reg_max
        self.ne = ne
        
        # Handle in_channels - can be int or sequence
        if isinstance(in_channels, int):
            in_channels = [in_channels] * self.num_levels
        elif isinstance(in_channels, (list, tuple)):
            assert len(in_channels) == self.num_levels, \
                f'in_channels length {len(in_channels)} must match ' \
                f'featmap_strides length {self.num_levels}'
        else:
            raise TypeError(
                f'in_channels must be int or sequence, got {type(in_channels)}')
        
        # Apply widen_factor
        in_channels = [int(c * widen_factor) for c in in_channels]
        
        # Create integrated OBB head
        self.obb_head = OBB(nc=num_classes, ne=ne, ch=tuple(in_channels))
        
        # Set stride for OBB head
        self.obb_head.stride = torch.tensor(featmap_strides, dtype=torch.float32)
        
        # Create DFL module for decoding bbox predictions
    
    def forward(self, feats: Tuple[Tensor, ...]) -> tuple:
        """Forward features from the upstream network.
        
        Args:
            feats (tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor with shape (N, C, H, W).
        
        Returns:
            tuple: A tuple containing:
                - cls_scores (list[Tensor]): Classification scores for all
                  scale levels, each is a 4D-tensor with shape
                  (N, num_base_priors * num_classes, H, W).
                - bbox_preds (list[Tensor]): Box regression predictions for
                  all scale levels, each is a 4D-tensor with shape
                  (N, num_base_priors * 4, H, W) in tblr format.
                - angle_preds (list[Tensor]): Angle predictions for all scale
                  levels, each is a 4D-tensor with shape
                  (N, num_base_priors * ne, H, W).
        """
        # Convert tuple to list for ultralytics OBB
        feat_list = list(feats)
        
        # Forward through ultralytics OBB
        # During training, OBB returns (x, angle) where x is list of (N, no, H, W)
        # During inference, OBB returns (y, (x, angle)) where y is decoded boxes
        if self.training:
            obb_outputs, angle_outputs = self.obb_head(feat_list)
        else:
            obb_outputs_tuple = self.obb_head(feat_list)
            if isinstance(obb_outputs_tuple, tuple) and len(obb_outputs_tuple) == 2:
                # (decoded_outputs, (raw_outputs, angle))
                obb_outputs = obb_outputs_tuple[1][0]  # raw outputs
                angle_outputs = obb_outputs_tuple[1][1]  # angle
            else:
                # Fallback: try to get from obb_head directly
                obb_outputs = obb_outputs_tuple
                if hasattr(self.obb_head, 'angle'):
                    angle_outputs = self.obb_head.angle
                else:
                    # Create dummy angle
                    total_points = sum([f.shape[2] * f.shape[3] for f in feat_list])
                    angle_outputs = torch.zeros(
                        feat_list[0].shape[0], self.ne, total_points,
                        device=feat_list[0].device, dtype=feat_list[0].dtype)
        
        # Parse outputs from ultralytics OBB
        # obb_outputs is a list of tensors, each with shape (N, no, H, W)
        # where no = num_classes + reg_max * 4
        cls_scores = []
        bbox_preds = []
        angle_preds = []
        
        # Calculate cumulative points for angle indexing
        cum_points = [0]
        for f in feat_list:
            cum_points.append(cum_points[-1] + f.shape[2] * f.shape[3])
        
        for i, output in enumerate(obb_outputs):
            N, no, H, W = output.shape
            
            # Split into cls and bbox
            # output shape: (N, num_classes + reg_max * 4, H, W)
            cls = output[:, :self.num_classes, :, :]  # (N, num_classes, H, W)
            bbox = output[:, self.num_classes:, :, :]  # (N, reg_max * 4, H, W)
            
            # Reshape to match mmyolo format
            # cls: (N, num_base_priors * num_classes, H, W)
            cls = cls.repeat(1, self.num_base_priors, 1, 1)
            cls_scores.append(cls)
            
            # Decode DFL format bbox to tblr format
            # bbox shape: (N, reg_max * 4, H, W)
            # Reshape to (N, reg_max * 4, H * W) for DFL
            bbox_flat = bbox.view(N, self.reg_max * 4, H * W)  # (N, reg_max * 4, H * W)
            # Apply DFL: (N, reg_max * 4, H * W) -> (N, 4, H * W)
            bbox_decoded = self.obb_head.dfl(bbox_flat)# - self.reg_max//2 # (N, 4, H * W)
            # Transpose to (N, H * W, 4)
            bbox_decoded = bbox_decoded.transpose(1, 2)  # (N, H * W, 4)
            # Scale by stride to get relative tblr format
            stride = self.featmap_strides[i]
            bbox_decoded = bbox_decoded * stride
            # Reshape back to (N, 4, H, W)
            bbox_decoded = bbox_decoded.view(N, H, W, 4).permute(0, 3, 1, 2)  # (N, 4, H, W)
            # Expand to (N, num_base_priors * 4, H, W)
            bbox_decoded = bbox_decoded.repeat(1, self.num_base_priors, 1, 1)
            bbox_preds.append(bbox_decoded)
            
            # Handle angle predictions
            # angle_outputs shape: (N, ne, total_points)
            # Extract the portion corresponding to this level
            start_idx = cum_points[i]
            end_idx = cum_points[i + 1]
            angle_flat = angle_outputs[:, :, start_idx:end_idx]  # (N, ne, H*W)
            angle = angle_flat.view(N, self.ne, H, W)  # (N, ne, H, W)
            # Expand to (N, num_base_priors * ne, H, W)
            angle = angle.repeat(1, self.num_base_priors, 1, 1)
            angle_preds.append(angle)
        
        return tuple(cls_scores), tuple(bbox_preds), tuple(angle_preds)
    
    def init_weights(self) -> None:
        """Initialize weights of the head."""
        super().init_weights()
        # Initialize OBB head biases
        # Note: bias_init requires stride to be set, which is done in __init__
        if hasattr(self.obb_head, 'bias_init') and len(self.obb_head.stride) > 0:
            try:
                self.obb_head.bias_init()
            except Exception as e:
                warnings.warn(
                    f'Failed to initialize OBB head biases: {e}. '
                    'This may cause large classification loss. '
                    'Make sure stride is set before calling init_weights.')
                # Fallback: manually initialize classification head biases
                self._init_cls_bias_fallback()
    
    def _init_cls_bias_fallback(self):
        """Fallback method to initialize classification head biases."""
        bias_cls = bias_init_with_prob(0.01)  # Initialize with low probability
        # cv3 is a ModuleList of Sequential modules
        # Each Sequential ends with a Conv2d that outputs classification scores
        for cv3_seq in self.obb_head.cv3:
            # Find the last Conv2d layer in the Sequential (classification output)
            for layer in reversed(cv3_seq):
                if isinstance(layer, nn.Conv2d):
                    if layer.bias is not None:
                        normal_init(layer, std=0.01, bias=bias_cls)
                    break


@MODELS.register_module()
class YOLOv10OBBHead(RTMDetRotatedHead):
    """YOLOv10 OBB Head using ultralytics OBB implementation.
    
    This head extends RTMDetRotatedHead to work with ultralytics OBB module
    which uses DFL (Distribution Focal Loss) for bbox regression.
    
    Args:
        head_module(ConfigType): Base module used for YOLOv10OBBHead.
            Should be YOLOv10OBBHeadModule.
        prior_generator: Points generator feature maps in
            2D points-based detectors.
        bbox_coder (:obj:`ConfigDict` or dict): Config of bbox coder.
        loss_cls (:obj:`ConfigDict` or dict): Config of classification loss.
        loss_bbox (:obj:`ConfigDict` or dict): Config of localization loss.
        loss_dfl (:obj:`ConfigDict` or dict, optional): Config of DFL loss.
            If None, DFL loss will not be used. Defaults to None.
        angle_version (str): Angle representations. Defaults to 'le90'.
        use_hbbox_loss (bool): If true, use horizontal bbox loss and
            loss_angle should not be None. Default to False.
        angle_coder (:obj:`ConfigDict` or dict): Config of angle coder.
        loss_angle (:obj:`ConfigDict` or dict, optional): Config of angle loss.
        train_cfg (:obj:`ConfigDict` or dict, optional): Training config of
            anchor head. Defaults to None.
        test_cfg (:obj:`ConfigDict` or dict, optional): Testing config of
            anchor head. Defaults to None.
        init_cfg (:obj:`ConfigDict` or list[:obj:`ConfigDict`] or dict or
            list[dict], optional): Initialization config dict.
            Defaults to None.
    """
    
    def __init__(
        self,
        head_module: ConfigType,
        prior_generator: ConfigType = dict(
            type='mmdet.MlvlPointGenerator', strides=[8, 16, 32],
            offset=0),
        bbox_coder: ConfigType = dict(type='DistanceAnglePointCoder'),
        loss_cls: ConfigType = dict(
            type='mmdet.QualityFocalLoss',
            use_sigmoid=True,
            beta=2.0,
            loss_weight=1.0),
        loss_bbox: ConfigType = dict(
            type='mmrotate.RotatedIoULoss', mode='linear',
            loss_weight=2.0),
        loss_dfl: Optional[ConfigType] = None,
        angle_version: str = 'le90',
        use_hbbox_loss: bool = False,
        angle_coder: ConfigType = dict(type='mmrotate.PseudoAngleCoder'),
        loss_angle: Optional[ConfigType] = None,
        train_cfg: Optional[ConfigType] = None,
        test_cfg: Optional[ConfigType] = None,
        init_cfg: Optional[ConfigType] = None):
        
        # Store DFL loss config
        self.loss_dfl_cfg = loss_dfl
        
        # Initialize parent class
        super().__init__(
            head_module=head_module,
            prior_generator=prior_generator,
            bbox_coder=bbox_coder,
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            angle_version=angle_version,
            use_hbbox_loss=use_hbbox_loss,
            angle_coder=angle_coder,
            loss_angle=loss_angle,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            init_cfg=init_cfg)
        
        # Build DFL loss if provided
        # Note: DFL loss requires distribution predictions, but bbox_preds are already
        # decoded in YOLOv10OBBHeadModule.forward. If DFL loss is needed, it should be
        # computed in the head_module or the design needs to be adjusted.
        if loss_dfl is not None:
            warnings.warn(
                'DFL loss is configured but bbox_preds are already decoded in '
                'YOLOv10OBBHeadModule.forward. DFL loss may not work correctly. '
                'Consider removing loss_dfl or adjusting the implementation.')
            self.loss_dfl = MODELS.build(loss_dfl)
        else:
            self.loss_dfl = None
        
        # Get reg_max from head_module (for reference, not used for decoding anymore)
        self.reg_max = getattr(self.head_module, 'reg_max', 16)
    
    def _decode_bbox_with_dfl(self, bbox_dist_preds: Tensor, 
                              priors: Tensor, 
                              strides: Tensor) -> Tensor:
        """Decode bbox predictions using DFL.
        
        Args:
            bbox_dist_preds (Tensor): Bbox distribution predictions with shape
                (N, num_points, reg_max * 4).
            priors (Tensor): Prior points with shape (num_points, 2).
            strides (Tensor): Strides with shape (num_points,).
        
        Returns:
            Tensor: Decoded bbox predictions with shape (N, num_points, 4).
        """
        if self.dfl is None:
            # Fallback: use simple decoding without DFL
            # This is a simplified version, may not be accurate
            bbox_preds = bbox_dist_preds.view(
                bbox_dist_preds.shape[0], -1, 4, self.reg_max)
            # Simple softmax and weighted sum
            bbox_preds = bbox_preds.softmax(dim=-1)
            # Create projection matrix (0 to reg_max-1)
            proj = torch.arange(self.reg_max, 
                              device=bbox_preds.device, 
                              dtype=bbox_preds.dtype)
            bbox_preds = (bbox_preds * proj).sum(dim=-1)
        else:
            # Use DFL from ultralytics
            bbox_dist_preds = bbox_dist_preds.view(
                bbox_dist_preds.shape[0], -1, 4, self.reg_max)
            bbox_preds = self.dfl(bbox_dist_preds)
        
        # Decode using distance2bbox (from mmdet)
        from mmdet.structures.bbox import distance2bbox
        bbox_preds = distance2bbox(priors, bbox_preds)
        
        return bbox_preds
    
    def predict_by_feat(
            self,
            cls_scores: List[Tensor],
            bbox_preds: List[Tensor],
            angle_preds: List[Tensor],
            objectnesses: Optional[List[Tensor]] = None,
            batch_img_metas: Optional[List[dict]] = None,
            cfg: Optional[ConfigDict] = None,
            rescale: bool = True,
            with_nms: bool = True) -> List[InstanceData]:
        """Transform a batch of output features extracted by the head into bbox
        results.
        
        Args:
            cls_scores (list[Tensor]): Classification scores for all
                scale levels, each is a 4D-tensor, has shape
                (batch_size, num_priors * num_classes, H, W).
            bbox_preds (list[Tensor]): Box regression predictions for all
                scale levels, each is a 4D-tensor, has shape
                (batch_size, num_priors * 4, H, W) in tblr format.
            angle_preds (list[Tensor]): Box angle for each scale level
                with shape (N, num_points * angle_dim, H, W)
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
            - bboxes (Tensor): Has a shape (num_instances, 5),
              the last dimension 4 arrange as (x, y, w, h, angle).
        """
        # bbox_preds are already decoded to tblr format in YOLOv10OBBHeadModule.forward
        # So we can directly call the parent class method
        return super().predict_by_feat(
            cls_scores=cls_scores,
            bbox_preds=bbox_preds,
            angle_preds=angle_preds,
            objectnesses=objectnesses,
            batch_img_metas=batch_img_metas,
            cfg=cfg,
            rescale=rescale,
            with_nms=with_nms)
 
    def loss_by_feat(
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
            bbox_preds (list[Tensor]): Box regression predictions for each scale
                level with shape (N, num_anchors * 4, H, W) in tblr format.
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
        # bbox_preds are already decoded to tblr format in YOLOv10OBBHeadModule.forward
        # So we can directly call the parent class method
        return super().loss_by_feat(
            cls_scores=cls_scores,
            bbox_preds=bbox_preds,
            angle_preds=angle_preds,
            batch_gt_instances=batch_gt_instances,
            batch_img_metas=batch_img_metas,
            batch_gt_instances_ignore=batch_gt_instances_ignore)

