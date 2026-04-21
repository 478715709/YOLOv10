_base_ = 'rtmdet-r_l_syncbn_fast_2xb4-36e_dota.py'

# ========================Modified for YOLOv10 OBB Head======================
# Replace RTMDetRotatedHead with YOLOv10OBBHead using ultralytics OBB
# This configuration uses ultralytics YOLOv10 OBB head instead of RTMDetRotatedHead

# Reuse variables from _base_ config using _base_.xxx syntax
# This ensures variables are properly inherited
num_classes = _base_.num_classes
widen_factor = _base_.widen_factor
strides = _base_.strides
angle_version = _base_.angle_version
qfl_beta = _base_.qfl_beta
loss_cls_weight = _base_.loss_cls_weight
loss_bbox_weight = _base_.loss_bbox_weight
# load_from = 'work_dirs/rtmdet-r_l_syncbn_fast_2xb4-36e_dota_yolov10_obb/epoch_3.pth'
# Override only the bbox_head part
model = dict(
    bbox_head=dict(
        type='YOLOv10OBBHead',
        head_module=dict(
            type='YOLOv10OBBHeadModule',
            num_classes=num_classes,
            in_channels=256,
            widen_factor=widen_factor,
            num_base_priors=1,
            featmap_strides=strides,
            reg_max=16,  # DFL reg_max, same as ultralytics default
            ne=1,  # Number of extra parameters for angle prediction
        ),
        prior_generator=dict(
            type='mmdet.MlvlPointGenerator', offset=0, strides=strides),
        bbox_coder=dict(
            type='DistanceAnglePointCoder', angle_version=angle_version),
        loss_cls=dict(
            type='mmdet.QualityFocalLoss',
            use_sigmoid=True,
            beta=qfl_beta,
            loss_weight=loss_cls_weight),
        loss_bbox=dict(
            type='mmrotate.RotatedIoULoss',
            mode='linear',
            loss_weight=loss_bbox_weight),
        # Optional: Add DFL loss for better training with DFL-based bbox regression
        # Uncomment the following if you want to use DFL loss
        # loss_dfl=dict(
        #     type='DistributionFocalLoss',
        #     loss_weight=0.25),
        angle_version=angle_version,
        angle_coder=dict(type='mmrotate.PseudoAngleCoder'),
        use_hbbox_loss=False,
        loss_angle=None),
)

