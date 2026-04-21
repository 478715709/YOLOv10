angle_version = 'le90'
backend_args = None
base_lr = 0.0015
batch_shapes_cfg = None
checkpoint = 'https://download.openmmlab.com/mmclassification/v0/resnet/resnet50_8xb32_in1k_20210831-ea4938fc.pth'
custom_hooks = [
    dict(
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        priority=49,
        strict_load=False,
        type='EMAHook',
        update_buffers=True),
]
custom_imports = dict(
    allow_failed_imports=False, imports=[
        'mmpretrain.models.backbones',
    ])
data_root = 'data/split_ss_dota_v1/'
dataset_type = 'YOLOv5DOTADataset'
deepen_factor = 1.0
default_hooks = dict(
    checkpoint=dict(
        interval=1, max_keep_ckpts=2, save_best='auto', type='CheckpointHook'),
    logger=dict(interval=10, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet.DetVisualizationHook'))
default_scope = 'mmyolo'
dsl_topk = 13
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
img_scale = (
    320,
    320,
)
last_stage_out_channels = 512
launcher = 'none'
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=True, type='LogProcessor', window_size=50)
loss_bbox_weight = 2.0
loss_cls_weight = 1.0
lr_start_factor = 1e-05
max_epochs = 300
max_keep_ckpts = 2
model = dict(
    backbone=dict(
        act_cfg=dict(inplace=True, type='SiLU'),
        arch='P5',
        deepen_factor=1.0,
        init_cfg=dict(
            checkpoint=
            'https://download.openmmlab.com/mmyolo/v0/yolov8/yolov8_l_syncbn_fast_8xb16-500e_coco/yolov8_l_syncbn_fast_8xb16-500e_coco_20230217_182526-189611b6.pth',
            prefix='backbone.',
            type='Pretrained'),
        last_stage_out_channels=512,
        norm_cfg=dict(eps=0.001, momentum=0.03, type='BN'),
        type='YOLOv8CSPDarknet',
        widen_factor=1.0),
    bbox_head=dict(
        angle_coder=dict(type='mmrotate.PseudoAngleCoder'),
        angle_version='le90',
        bbox_coder=dict(angle_version='le90', type='DistanceAnglePointCoder'),
        head_module=dict(
            act_cfg=dict(inplace=True, type='SiLU'),
            feat_channels=256,
            featmap_strides=[
                8,
                16,
                32,
            ],
            in_channels=[
                256,
                512,
                512,
            ],
            ne=1,
            norm_cfg=dict(type='BN'),
            num_base_priors=1,
            num_classes=15,
            pred_kernel_size=1,
            reg_max=16,
            share_conv=True,
            stacked_convs=2,
            type='NativeYOLOv10OBBHeadModule',
            widen_factor=1.0),
        loss_angle=None,
        loss_bbox=dict(
            loss_weight=2.0, mode='linear', type='mmrotate.RotatedIoULoss'),
        loss_cls=dict(
            beta=2.0,
            loss_weight=1.0,
            type='mmdet.QualityFocalLoss',
            use_sigmoid=True),
        one2one_assigner=dict(
            batch_iou=False,
            iou_calculator=dict(type='mmrotate.RBboxOverlaps2D'),
            num_classes=15,
            topk=1,
            type='BatchDynamicSoftLabelAssigner'),
        prior_generator=dict(
            offset=0, strides=[
                8,
                16,
                32,
            ], type='mmdet.MlvlPointGenerator'),
        type='NativeYOLOv10OBBHead',
        use_hbbox_loss=False),
    data_preprocessor=dict(
        bgr_to_rgb=False,
        mean=[
            103.53,
            116.28,
            123.675,
        ],
        pad_size_divisor=32,
        std=[
            57.375,
            57.12,
            58.395,
        ],
        type='mmdet.DetDataPreprocessor'),
    neck=dict(
        act_cfg=dict(inplace=True, type='SiLU'),
        deepen_factor=1.0,
        in_channels=[
            256,
            512,
            512,
        ],
        norm_cfg=dict(eps=0.001, momentum=0.03, type='BN'),
        num_csp_blocks=3,
        out_channels=[
            256,
            512,
            512,
        ],
        type='YOLOv8PAFPN',
        widen_factor=1.0),
    test_cfg=dict(
        decode_with_angle=True,
        max_per_img=500,
        multi_label=True,
        nms=dict(iou_threshold=1.0, type='nms_rotated'),
        nms_pre=10000,
        score_thr=0.05),
    train_cfg=dict(
        allowed_border=-1,
        assigner=dict(
            batch_iou=False,
            iou_calculator=dict(type='mmrotate.RBboxOverlaps2D'),
            num_classes=15,
            topk=13,
            type='BatchDynamicSoftLabelAssigner'),
        debug=False,
        pos_weight=-1),
    type='YOLODetector')
model_test_cfg = dict(
    decode_with_angle=True,
    max_per_img=500,
    multi_label=True,
    nms=dict(iou_threshold=1.0, type='nms_rotated'),
    nms_pre=10000,
    score_thr=0.05)
norm_cfg = dict(eps=0.001, momentum=0.03, type='BN')
num_classes = 15
optim_wrapper = dict(
    clip_grad=dict(max_norm=35, norm_type=2),
    optimizer=dict(lr=0.0015, type='AdamW', weight_decay=0.05),
    paramwise_cfg=dict(
        bias_decay_mult=0, bypass_duplicate=True, norm_decay_mult=0),
    type='OptimWrapper')
param_scheduler = [
    dict(begin=0, by_epoch=True, end=3, start_factor=1e-05, type='LinearLR'),
    dict(
        T_max=297,
        begin=3,
        by_epoch=True,
        convert_to_iter_based=True,
        end=300,
        eta_min=7.500000000000001e-05,
        type='CosineAnnealingLR'),
]
persistent_workers = True
qfl_beta = 2.0
random_rotate_ratio = 0.5
resume = False
rotate_rect_obj_labels = [
    9,
    11,
]
save_checkpoint_intervals = 1
strides = [
    8,
    16,
    32,
]
submission_dir = './work_dirs/rtmdet-r_l_syncbn_fast_2xb4-36e_dota_v8/submission'
test_cfg = dict(type='TestLoop')
test_data_prefix = 'test/images/'
test_dataloader = dict(
    batch_size=8,
    dataset=dict(
        ann_file='val/annfiles/',
        batch_shapes_cfg=None,
        data_prefix=dict(img_path='val/images/'),
        data_root='data/split_ss_dota_v1/',
        pipeline=[
            dict(backend_args=None, type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=(
                320,
                320,
            ), type='mmdet.Resize'),
            dict(
                pad_val=dict(img=(
                    114,
                    114,
                    114,
                )),
                size=(
                    320,
                    320,
                ),
                type='mmdet.Pad'),
            dict(
                _scope_='mmdet',
                box_type='qbox',
                type='LoadAnnotations',
                with_bbox=True),
            dict(
                box_type_mapping=dict(gt_bboxes='rbox'),
                type='mmrotate.ConvertBoxType'),
            dict(
                meta_keys=(
                    'img_id',
                    'img_path',
                    'ori_shape',
                    'img_shape',
                    'scale_factor',
                ),
                type='mmdet.PackDetInputs'),
        ],
        test_mode=True,
        type='YOLOv5DOTADataset'),
    drop_last=False,
    num_workers=1,
    persistent_workers=True,
    pin_memory=False,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(metric='mAP', type='mmrotate.DOTAMetric')
test_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(keep_ratio=True, scale=(
        320,
        320,
    ), type='mmdet.Resize'),
    dict(
        pad_val=dict(img=(
            114,
            114,
            114,
        )),
        size=(
            320,
            320,
        ),
        type='mmdet.Pad'),
    dict(
        meta_keys=(
            'img_id',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor',
        ),
        type='mmdet.PackDetInputs'),
]
train_ann_file = 'train/annfiles/'
train_batch_size_per_gpu = 36
train_cfg = dict(
    dynamic_intervals=[
        (
            280,
            1,
        ),
    ],
    max_epochs=300,
    type='EpochBasedTrainLoop',
    val_interval=10)
train_data_prefix = 'train/images/'
train_dataloader = dict(
    batch_size=36,
    dataset=dict(
        ann_file='train/annfiles/',
        data_prefix=dict(img_path='train/images/'),
        data_root='data/split_ss_dota_v1/',
        filter_cfg=dict(filter_empty_gt=True),
        pipeline=[
            dict(backend_args=None, type='LoadImageFromFile'),
            dict(box_type='qbox', type='LoadAnnotations', with_bbox=True),
            dict(
                box_type_mapping=dict(gt_bboxes='rbox'),
                type='mmrotate.ConvertBoxType'),
            dict(keep_ratio=True, scale=(
                320,
                320,
            ), type='mmdet.Resize'),
            dict(
                direction=[
                    'horizontal',
                    'vertical',
                    'diagonal',
                ],
                prob=0.75,
                type='mmdet.RandomFlip'),
            dict(
                angle_range=180,
                prob=0.5,
                rect_obj_labels=[
                    9,
                    11,
                ],
                rotate_type='mmrotate.Rotate',
                type='mmrotate.RandomRotate'),
            dict(
                pad_val=dict(img=(
                    114,
                    114,
                    114,
                )),
                size=(
                    320,
                    320,
                ),
                type='mmdet.Pad'),
            dict(angle_version='le90', type='RegularizeRotatedBox'),
            dict(type='mmdet.PackDetInputs'),
        ],
        type='YOLOv5DOTADataset'),
    num_workers=12,
    persistent_workers=True,
    pin_memory=False,
    sampler=dict(shuffle=False, type='DefaultSampler'))
train_num_workers = 12
train_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(box_type='qbox', type='LoadAnnotations', with_bbox=True),
    dict(
        box_type_mapping=dict(gt_bboxes='rbox'),
        type='mmrotate.ConvertBoxType'),
    dict(keep_ratio=True, scale=(
        320,
        320,
    ), type='mmdet.Resize'),
    dict(
        direction=[
            'horizontal',
            'vertical',
            'diagonal',
        ],
        prob=0.75,
        type='mmdet.RandomFlip'),
    dict(
        angle_range=180,
        prob=0.5,
        rect_obj_labels=[
            9,
            11,
        ],
        rotate_type='mmrotate.Rotate',
        type='mmrotate.RandomRotate'),
    dict(
        pad_val=dict(img=(
            114,
            114,
            114,
        )),
        size=(
            320,
            320,
        ),
        type='mmdet.Pad'),
    dict(angle_version='le90', type='RegularizeRotatedBox'),
    dict(type='mmdet.PackDetInputs'),
]
val_ann_file = 'val/annfiles/'
val_batch_size_per_gpu = 8
val_cfg = dict(type='ValLoop')
val_data_prefix = 'val/images/'
val_dataloader = dict(
    batch_size=8,
    dataset=dict(
        ann_file='val/annfiles/',
        batch_shapes_cfg=None,
        data_prefix=dict(img_path='val/images/'),
        data_root='data/split_ss_dota_v1/',
        pipeline=[
            dict(backend_args=None, type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=(
                320,
                320,
            ), type='mmdet.Resize'),
            dict(
                pad_val=dict(img=(
                    114,
                    114,
                    114,
                )),
                size=(
                    320,
                    320,
                ),
                type='mmdet.Pad'),
            dict(
                _scope_='mmdet',
                box_type='qbox',
                type='LoadAnnotations',
                with_bbox=True),
            dict(
                box_type_mapping=dict(gt_bboxes='rbox'),
                type='mmrotate.ConvertBoxType'),
            dict(
                meta_keys=(
                    'img_id',
                    'img_path',
                    'ori_shape',
                    'img_shape',
                    'scale_factor',
                ),
                type='mmdet.PackDetInputs'),
        ],
        test_mode=True,
        type='YOLOv5DOTADataset'),
    drop_last=False,
    num_workers=1,
    persistent_workers=True,
    pin_memory=False,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(metric='mAP', type='mmrotate.DOTAMetric')
val_num_workers = 1
val_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(keep_ratio=True, scale=(
        320,
        320,
    ), type='mmdet.Resize'),
    dict(
        pad_val=dict(img=(
            114,
            114,
            114,
        )),
        size=(
            320,
            320,
        ),
        type='mmdet.Pad'),
    dict(
        _scope_='mmdet',
        box_type='qbox',
        type='LoadAnnotations',
        with_bbox=True),
    dict(
        box_type_mapping=dict(gt_bboxes='rbox'),
        type='mmrotate.ConvertBoxType'),
    dict(
        meta_keys=(
            'img_id',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor',
        ),
        type='mmdet.PackDetInputs'),
]
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    name='visualizer',
    type='mmrotate.RotLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
    ])
weight_decay = 0.05
widen_factor = 1.0
work_dir = './work_dirs\\yolov8_l_yolov10_obb_dota_v2'
