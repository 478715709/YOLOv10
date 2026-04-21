_base_ = 'rtmdet-r_l_syncbn_fast_2xb4-36e_dota_v8.py'

deepen_factor = 1.00
widen_factor = 1.00
last_stage_out_channels = 512
dsl_topk = 13
norm_cfg = dict(type='BN', momentum=0.03, eps=0.001)
num_classes = _base_.num_classes
strides = _base_.strides
angle_version = _base_.angle_version
qfl_beta = _base_.qfl_beta
loss_cls_weight = _base_.loss_cls_weight
loss_bbox_weight = _base_.loss_bbox_weight


model_test_cfg = dict(
    multi_label=True,
    decode_with_angle=True,
    nms_pre=10000,
    score_thr=0.05,

    nms=dict(type='nms_rotated', iou_threshold=1.0),

    max_per_img=500)

model = dict(

    backbone=dict(
        _delete_=True,
        type='YOLOv8CSPDarknet',
        arch='P5',
        last_stage_out_channels=last_stage_out_channels,
        deepen_factor=deepen_factor,
        widen_factor=widen_factor,
        norm_cfg=norm_cfg,
        act_cfg=dict(type='SiLU', inplace=True),
        init_cfg=dict(
            type='Pretrained',
            checkpoint='https://download.openmmlab.com/mmyolo/v0/yolov8/yolov8_l_syncbn_fast_8xb16-500e_coco/yolov8_l_syncbn_fast_8xb16-500e_coco_20230217_182526-189611b6.pth',
            prefix='backbone.'
        )
    ),
    
    # 2. 替换为 YOLOv8 Neck
    neck=dict(
        _delete_=True,
        type='YOLOv8PAFPN',
        deepen_factor=deepen_factor,
        widen_factor=widen_factor,
        in_channels=[256, 512, last_stage_out_channels],
        out_channels=[256, 512, last_stage_out_channels],
        num_csp_blocks=3,
        norm_cfg=norm_cfg,
        act_cfg=dict(type='SiLU', inplace=True)
    ),
    
    bbox_head=dict(
        type='NativeYOLOv10OBBHead',  
        head_module=dict(
            type='NativeYOLOv10OBBHeadModule', 
            num_classes=num_classes,
            in_channels=[256, 512, last_stage_out_channels], 
            widen_factor=widen_factor,
            num_base_priors=1,
            featmap_strides=strides,
            reg_max=16,  
            ne=1,        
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

        
        angle_version=angle_version,
        angle_coder=dict(type='mmrotate.PseudoAngleCoder'),
        use_hbbox_loss=False,
        loss_angle=None,
        
        one2one_assigner=dict(
            type='BatchDynamicSoftLabelAssigner',
            num_classes=num_classes,
            topk=1,
            iou_calculator=dict(type='mmrotate.RBboxOverlaps2D'),
            batch_iou=False)
    ),
    
    train_cfg=dict(
        assigner=dict(
            type='BatchDynamicSoftLabelAssigner',
            num_classes=num_classes,
            topk=dsl_topk,  # 默认为 13
            iou_calculator=dict(type='mmrotate.RBboxOverlaps2D'),
            batch_iou=False),
        allowed_border=-1,
        pos_weight=-1,
        debug=False),
        
    test_cfg=model_test_cfg,
)