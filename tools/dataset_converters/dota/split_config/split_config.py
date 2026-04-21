# split_config.py
patch_sizes = [1024, 512]       # 切片尺寸（支持多尺寸）
patch_overlap_sizes = [200, 100]# 切片重叠区域尺寸（与 patch_sizes 一一对应）
img_resize_ratio = [1.0]        # 图像缩放比例（1.0 表示不缩放）
min_img_ratio = 0.6             # 有效切片的最小图像占比（过滤边缘过小的切片）
iof_thr = 0.1                   # 标注与切片的重叠阈值（IOF）
padding = True                  # 是否对边缘切片补边（避免尺寸不足）
padding_value = [0, 0, 0]       # 补边的像素值（RGB，黑色）