from PIL import Image
import os

def batch_jpg_to_png(input_dir, output_dir=None, delete_original=False):
    """
    批量将指定目录下的 JPG 图片转换为 PNG 格式
    
    Args:
        input_dir (str): 存放 JPG 图片的源目录
        output_dir (str): 转换后 PNG 图片的输出目录，None 则与源目录同路径
        delete_original (bool): 是否删除原始 JPG 文件（默认不删除，避免数据丢失）
    """
    # 处理输出目录：未指定则使用源目录，否则创建输出目录
    if output_dir is None:
        output_dir = input_dir
    else:
        os.makedirs(output_dir, exist_ok=True)
    
    # 统计转换成功/失败的文件数
    success_count = 0
    fail_count = 0
    failed_files = []
    
    # 遍历目录下所有文件
    for filename in os.listdir(input_dir):
        # 仅处理 .jpg / .jpeg 后缀的文件（忽略大小写）
        if filename.lower().endswith(('.jpg', '.jpeg')):
            # 拼接源文件路径和输出文件路径
            jpg_path = os.path.join(input_dir, filename)
            # 替换后缀为 .png，保留原文件名
            png_filename = os.path.splitext(filename)[0] + '.png'
            png_path = os.path.join(output_dir, png_filename)
            
            try:
                # 打开 JPG 图片并转换为 PNG 保存
                with Image.open(jpg_path) as img:
                    # 处理可能的 RGBA 转 RGB（避免透明通道问题）
                    if img.mode in ('RGBA', 'P'):
                        img = img.convert('RGB')
                    img.save(png_path, 'PNG', quality=95)
                
                # 可选：删除原始 JPG 文件（谨慎使用）
                if delete_original:
                    os.remove(jpg_path)
                
                success_count += 1
                print(f"✅ 转换成功: {filename} -> {png_filename}")
            
            except Exception as e:
                fail_count += 1
                failed_files.append(filename)
                print(f"❌ 转换失败: {filename} - 原因: {str(e)}")
    
    # 输出转换总结
    print("\n" + "="*50)
    print(f"转换完成！总计处理 {success_count + fail_count} 个文件")
    print(f"✅ 成功: {success_count} 个")
    print(f"❌ 失败: {fail_count} 个")
    if failed_files:
        print(f"失败文件列表: {failed_files}")

# 主程序入口
if __name__ == "__main__":
    # -------------------------- 配置参数 --------------------------
    INPUT_FOLDER = r"D:\mmYOLOv10\data\split_ss_dota\test\images"  # 替换为你的 JPG 图片文件夹路径
    OUTPUT_FOLDER = r"D:\mmYOLOv10\data\split_ss_dota\test\images"  # 转换后 PNG 保存的文件夹（None 则覆盖原目录）
    DELETE_ORIGINAL = True  # 禁止删除原始 JPG 文件（建议保持 False）
    # -------------------------------------------------------------
    
    # 执行批量转换
    batch_jpg_to_png(
        input_dir=INPUT_FOLDER,
        output_dir=OUTPUT_FOLDER,
        delete_original=DELETE_ORIGINAL
    )