"""
COCO格式转YOLOv5格式
将NightOwls数据集的COCO JSON标注转换为YOLOv5所需的TXT格式
"""

import json
import os
from pathlib import Path
from tqdm import tqdm


def convert_bbox_coco_to_yolo(size, box):
    """
    将COCO的bbox转换为YOLO格式
    
    COCO格式: [x_min, y_min, width, height] (绝对坐标)
    YOLO格式: [x_center, y_center, width, height] (相对坐标，归一化到0-1)
    
    Args:
        size: (width, height) 图片尺寸
        box: [x, y, w, h] COCO格式的bbox
        
    Returns:
        [x_center, y_center, w, h] YOLO格式的bbox (归一化)
    """
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    
    # COCO bbox: [x_min, y_min, width, height]
    x, y, w, h = box
    
    # 计算中心点坐标
    x_center = x + w / 2.0
    y_center = y + h / 2.0
    
    # 归一化
    x_center *= dw
    y_center *= dh
    w *= dw
    h *= dh
    
    return x_center, y_center, w, h


def convert_coco_to_yolo(json_file, output_dir, image_dir=None):
    """
    转换COCO JSON到YOLO TXT格式
    
    Args:
        json_file: COCO JSON标注文件路径
        output_dir: 输出TXT文件的目录
        image_dir: 图片目录(可选，用于验证)
    """
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 读取COCO JSON
    print(f"读取COCO文件: {json_file}")
    with open(json_file, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)
    
    # 创建图片ID到文件名和尺寸的映射
    images = {}
    for img in coco_data['images']:
        images[img['id']] = {
            'file_name': img['file_name'],
            'width': img['width'],
            'height': img['height']
        }
    
    # 创建图片ID到标注的映射
    img_to_anns = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)
    
    # 统计信息
    total_images = len(images)
    total_annotations = len(coco_data['annotations'])
    
    print(f"总图片数: {total_images}")
    print(f"总标注数: {total_annotations}")
    print(f"开始转换...")
    
    # 转换每张图片的标注
    converted_count = 0
    empty_count = 0
    
    for img_id, img_info in tqdm(images.items(), desc="转换进度"):
        file_name = img_info['file_name']
        img_w = img_info['width']
        img_h = img_info['height']
        
        # 输出TXT文件路径
        txt_name = Path(file_name).stem + '.txt'
        txt_path = os.path.join(output_dir, txt_name)
        
        # 获取该图片的所有标注
        anns = img_to_anns.get(img_id, [])
        
        # 写入YOLO格式标注
        with open(txt_path, 'w') as f:
            for ann in anns:
                # 跳过iscrowd=1的标注
                if ann.get('iscrowd', 0) == 1:
                    continue
                
                # 获取bbox
                bbox = ann['bbox']
                
                # 转换为YOLO格式
                x_center, y_center, w, h = convert_bbox_coco_to_yolo(
                    (img_w, img_h), bbox
                )
                
                # YOLO格式: class_id x_center y_center width height
                # NightOwls只有一个类别: pedestrian (class_id=0)
                class_id = 0
                
                # 写入文件
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
        
        if len(anns) == 0:
            empty_count += 1
        else:
            converted_count += 1
    
    print(f"\n转换完成!")
    print(f"成功转换: {converted_count} 张图片")
    print(f"空标注图片: {empty_count} 张")
    print(f"输出目录: {output_dir}")


def verify_conversion(yolo_txt_dir, coco_json_file, num_samples=5):
    """
    验证转换结果
    
    Args:
        yolo_txt_dir: YOLO TXT标注目录
        coco_json_file: COCO JSON文件
        num_samples: 抽样验证数量
    """
    import random
    
    print("\n验证转换结果...")
    
    # 读取COCO数据
    with open(coco_json_file, 'r') as f:
        coco_data = json.load(f)
    
    # 随机抽取几个样本验证
    sample_images = random.sample(coco_data['images'], min(num_samples, len(coco_data['images'])))
    
    for img in sample_images:
        img_id = img['id']
        file_name = img['file_name']
        
        # 统计COCO标注数量
        coco_count = sum(1 for ann in coco_data['annotations'] 
                        if ann['image_id'] == img_id and ann.get('iscrowd', 0) == 0)
        
        # 统计YOLO标注数量
        txt_name = Path(file_name).stem + '.txt'
        txt_path = os.path.join(yolo_txt_dir, txt_name)
        
        if os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                yolo_count = len(f.readlines())
        else:
            yolo_count = 0
        
        status = "✓" if coco_count == yolo_count else "✗"
        print(f"{status} {file_name}: COCO={coco_count}, YOLO={yolo_count}")


if __name__ == '__main__':
    # 配置路径
    project_root = Path(__file__).parent.parent.parent
    dataset_root = project_root / 'dataset' / 'nightowls'
    
    # 转换训练集
    print("="*60)
    print("转换训练集")
    print("="*60)
    convert_coco_to_yolo(
        json_file=str(dataset_root / 'annotations' / 'instances_train.json'),
        output_dir=str(dataset_root / 'labels' / 'train'),
        image_dir=str(dataset_root / 'images' / 'train')
    )
    
    # 验证训练集转换
    verify_conversion(
        yolo_txt_dir=str(dataset_root / 'labels' / 'train'),
        coco_json_file=str(dataset_root / 'annotations' / 'instances_train.json'),
        num_samples=5
    )
    
    # 转换验证集
    print("\n" + "="*60)
    print("转换验证集")
    print("="*60)
    convert_coco_to_yolo(
        json_file=str(dataset_root / 'annotations' / 'instances_val.json'),
        output_dir=str(dataset_root / 'labels' / 'val'),
        image_dir=str(dataset_root / 'images' / 'val')
    )
    
    # 验证验证集转换
    verify_conversion(
        yolo_txt_dir=str(dataset_root / 'labels' / 'val'),
        coco_json_file=str(dataset_root / 'annotations' / 'instances_val.json'),
        num_samples=5
    )
    
    print("\n" + "="*60)
    print("转换完成！")
    print("="*60)
    print(f"训练集标注: {dataset_root / 'labels' / 'train'}")
    print(f"验证集标注: {dataset_root / 'labels' / 'val'}")
