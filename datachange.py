import os
import argparse

def convert_annotation_format(input_dir, output_dir, default_difficulty=0, file_ext=".txt"):
    """
    批量转换标注文件格式
    
    参数:
        input_dir: 输入文件夹路径，存放原始标注文件
        output_dir: 输出文件夹路径，存放转换后的标注文件
        default_difficulty: 默认难度值，可根据需要修改
        file_ext: 标注文件扩展名，默认.txt
    """
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取输入目录下所有标注文件
    annotation_files = [f for f in os.listdir(input_dir) if f.endswith(file_ext)]
    
    if not annotation_files:
        print(f"⚠️ 在 {input_dir} 目录下未找到 {file_ext} 格式的标注文件")
        return
    
    converted_count = 0
    failed_files = []
    
    for file_name in annotation_files:
        input_file_path = os.path.join(input_dir, file_name)
        output_file_path = os.path.join(output_dir, file_name)
        
        try:
            with open(input_file_path, 'r', encoding='utf-8') as infile, \
                 open(output_file_path, 'w', encoding='utf-8') as outfile:
                
                # 逐行处理
                for line_num, line in enumerate(infile, 1):
                    # 去除首尾空白字符
                    line = line.strip()
                    if not line:  # 跳过空行
                        continue
                    
                    # 拆分原始数据
                    parts = line.split(',')
                    if len(parts) != 5:
                        print(f"⚠️ 文件 {file_name} 第 {line_num} 行格式错误，跳过该行: {line}")
                        continue
                    
                    # 重组数据：坐标部分用空格分隔，添加难度字段
                    coordinates = ' '.join(parts[:4])  # xy xy xy xy
                    class_label = parts[4]            # class
                    difficulty = str(default_difficulty)  # difficulty
                    
                    # 拼接新格式并写入
                    new_line = f"{coordinates} {class_label} {difficulty}\n"
                    outfile.write(new_line)
            
            converted_count += 1
            print(f"✅ 成功转换: {file_name}")
        
        except Exception as e:
            failed_files.append((file_name, str(e)))
            print(f"❌ 转换失败: {file_name} - {e}")
    
    # 输出转换统计
    print("\n" + "="*50)
    print(f"转换完成！总计: {len(annotation_files)} 文件")
    print(f"成功: {converted_count} | 失败: {len(failed_files)}")
    
    if failed_files:
        print("\n失败文件列表:")
        for file, error in failed_files:
            print(f"  - {file}: {error}")

if __name__ == "__main__":
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='批量转换标注文件格式')
    parser.add_argument('--input', '-i', required=True, help='输入标注文件目录')
    parser.add_argument('--output', '-o', required=True, help='输出标注文件目录')
    parser.add_argument('--difficulty', '-d', type=int, default=0, 
                        help='默认难度值（默认0）')
    parser.add_argument('--ext', '-e', default='.txt', 
                        help='标注文件扩展名（默认.txt）')
    
    # 解析参数
    args = parser.parse_args()
    
    # 执行转换
    convert_annotation_format(
        input_dir=args.input,
        output_dir=args.output,
        default_difficulty=args.difficulty,
        file_ext=args.ext
    )