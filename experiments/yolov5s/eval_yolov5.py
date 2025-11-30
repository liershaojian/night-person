"""
YOLOv5s评估脚本 - NightOwls验证集
"""

import os
import sys
from pathlib import Path


def evaluate_yolov5(weights, data_yaml, img_size=640, batch_size=32,
                    device='0', task='val', save_json=True):
    """
    评估YOLOv5模型
    
    Args:
        weights: 模型权重文件
        data_yaml: 数据集配置文件
        img_size: 输入图片尺寸
        batch_size: 批次大小
        device: GPU设备
        task: 'val' or 'test'
        save_json: 是否保存COCO格式的结果JSON
    """
    
    try:
        from yolov5 import val as yolo_val
    except ImportError:
        print("请先安装YOLOv5:")
        print("pip install yolov5")
        sys.exit(1)
    
    # 评估参数
    val_args = [
        '--weights', weights,
        '--data', data_yaml,
        '--img', str(img_size),
        '--batch', str(batch_size),
        '--device', device,
        '--task', task,
        '--verbose',  # 详细输出
        '--save-txt',  # 保存检测结果
        '--save-conf',  # 保存置信度
    ]
    
    if save_json:
        val_args.append('--save-json')
    
    print("\n" + "="*60)
    print("开始评估YOLOv5s")
    print("="*60)
    print(f"权重文件: {weights}")
    print(f"数据集: {data_yaml}")
    print(f"图片尺寸: {img_size}")
    print(f"批次大小: {batch_size}")
    print("="*60 + "\n")
    
    # 执行评估
    results = yolo_val.run(**yolo_val.parse_opt(val_args))
    
    print("\n" + "="*60)
    print("评估完成!")
    print("="*60)
    
    return results


def test_speed(weights, img_size=640, device='0', iterations=100):
    """
    测试模型推理速度
    
    Args:
        weights: 模型权重
        img_size: 图片尺寸
        device: 设备
        iterations: 测试迭代次数
    """
    import torch
    import time
    import numpy as np
    
    # 加载模型
    model = torch.hub.load('ultralytics/yolov5', 'custom', path=weights)
    
    if device == 'cpu':
        model.cpu()
    else:
        model.cuda()
    
    model.eval()
    
    # 创建随机输入
    dummy_input = torch.randn(1, 3, img_size, img_size)
    if device != 'cpu':
        dummy_input = dummy_input.cuda()
    
    # 预热
    print("预热中...")
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy_input)
    
    # 测速
    print(f"开始测速 ({iterations}次迭代)...")
    times = []
    
    for _ in range(iterations):
        start = time.time()
        with torch.no_grad():
            _ = model(dummy_input)
        if device != 'cpu':
            torch.cuda.synchronize()
        elapsed = (time.time() - start) * 1000  # ms
        times.append(elapsed)
    
    # 统计
    times = np.array(times)
    avg_time = np.mean(times)
    std_time = np.std(times)
    fps = 1000.0 / avg_time
    
    print("\n" + "="*60)
    print("速度测试结果")
    print("="*60)
    print(f"平均推理时间: {avg_time:.2f} ± {std_time:.2f} ms")
    print(f"FPS: {fps:.2f}")
    print(f"最小时间: {np.min(times):.2f} ms")
    print(f"最大时间: {np.max(times):.2f} ms")
    print("="*60)
    
    return {
        'avg_time': avg_time,
        'std_time': std_time,
        'fps': fps,
        'min_time': np.min(times),
        'max_time': np.max(times)
    }


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='评估YOLOv5s模型')
    parser.add_argument('--weights', type=str, required=True,
                       help='模型权重文件')
    parser.add_argument('--data', type=str, default='nightowls.yaml',
                       help='数据集配置文件')
    parser.add_argument('--img-size', type=int, default=640,
                       help='输入图片尺寸')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--device', type=str, default='0',
                       help='GPU设备ID')
    parser.add_argument('--task', type=str, default='val',
                       choices=['val', 'test'],
                       help='评估任务类型')
    parser.add_argument('--test-speed', action='store_true',
                       help='测试推理速度')
    
    args = parser.parse_args()
    
    # 评估模型
    evaluate_yolov5(
        weights=args.weights,
        data_yaml=args.data,
        img_size=args.img_size,
        batch_size=args.batch_size,
        device=args.device,
        task=args.task
    )
    
    # 速度测试
    if args.test_speed:
        test_speed(
            weights=args.weights,
            img_size=args.img_size,
            device=args.device
        )
