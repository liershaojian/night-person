"""
YOLOv5s训练脚本 - NightOwls夜间行人检测
"""

import os
import sys
import yaml
from pathlib import Path


def create_dataset_yaml(data_root, output_path='nightowls.yaml'):
    """创建YOLOv5数据集配置文件"""
    
    config = {
        'path': str(Path(data_root).absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': 1,  # 类别数量
        'names': ['pedestrian']  # 类别名称
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True, sort_keys=False)
    
    print(f"✓ 数据集配置已创建: {output_path}")
    return output_path


def train_yolov5(data_yaml, img_size=640, batch_size=16, epochs=100, 
                 weights='yolov5s.pt', device='0', project='runs/train',
                 name='nightowls_yolov5s', hyp='hyp.scratch-low.yaml'):
    """
    训练YOLOv5模型
    
    Args:
        data_yaml: 数据集配置文件
        img_size: 输入图片尺寸
        batch_size: 批次大小
        epochs: 训练轮数
        weights: 预训练权重
        device: GPU设备
        project: 项目目录
        name: 实验名称
        hyp: 超参数配置文件
    """
    
    # 导入YOLOv5训练模块
    try:
        import torch
        from yolov5 import train as yolo_train
    except ImportError:
        print("请先安装YOLOv5:")
        print("pip install yolov5")
        sys.exit(1)
    
    # 训练参数
    train_args = [
        '--img', str(img_size),
        '--batch', str(batch_size),
        '--epochs', str(epochs),
        '--data', data_yaml,
        '--weights', weights,
        '--device', device,
        '--project', project,
        '--name', name,
        '--hyp', hyp,
        '--cache',  # 缓存图片以加速训练
        '--workers', '8',
        '--patience', '50',  # 早停patience
        '--save-period', '10',  # 每10个epoch保存一次
    ]
    
    print("\n" + "="*60)
    print("开始训练YOLOv5s")
    print("="*60)
    print(f"数据集: {data_yaml}")
    print(f"图片尺寸: {img_size}")
    print(f"批次大小: {batch_size}")
    print(f"训练轮数: {epochs}")
    print(f"设备: GPU {device}")
    print("="*60 + "\n")
    
    # 执行训练
    yolo_train.run(**yolo_train.parse_opt(train_args))
    
    print("\n" + "="*60)
    print("训练完成!")
    print(f"模型保存在: {project}/{name}")
    print("="*60)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='训练YOLOv5s模型')
    parser.add_argument('--data-root', type=str, 
                       default='../../dataset/nightowls',
                       help='数据集根目录')
    parser.add_argument('--img-size', type=int, default=640,
                       help='输入图片尺寸')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='批次大小')
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--weights', type=str, default='yolov5s.pt',
                       help='预训练权重')
    parser.add_argument('--device', type=str, default='0',
                       help='GPU设备ID')
    parser.add_argument('--hyp', type=str, default='hyp.scratch-low.yaml',
                       help='超参数配置文件')
    
    args = parser.parse_args()
    
    # 创建数据集配置
    data_yaml = create_dataset_yaml(args.data_root)
    
    # 训练模型
    train_yolov5(
        data_yaml=data_yaml,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        weights=args.weights,
        device=args.device,
        hyp=args.hyp
    )
