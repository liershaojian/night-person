"""
Faster R-CNN评估脚本 - NightOwls验证集
使用MMDetection框架
"""

import os
import sys
import json
import time
import numpy as np
from pathlib import Path


def evaluate_faster_rcnn(config_file, checkpoint_file, 
                         work_dir='work_dirs/faster_rcnn_eval',
                         show=False, show_dir=None):
    """
    评估Faster R-CNN模型
    
    Args:
        config_file: 配置文件路径
        checkpoint_file: checkpoint文件路径
        work_dir: 工作目录
        show: 是否显示检测结果
        show_dir: 结果可视化保存目录
    """
    
    try:
        from mmengine.config import Config
        from mmengine.runner import Runner
        from mmdet.apis import init_detector, inference_detector
    except ImportError:
        print("请先安装MMDetection:")
        print("pip install mmdet")
        sys.exit(1)
    
    # 加载配置
    cfg = Config.fromfile(config_file)
    cfg.work_dir = work_dir
    
    print("\n" + "="*60)
    print("开始评估Faster R-CNN")
    print("="*60)
    print(f"配置文件: {config_file}")
    print(f"权重文件: {checkpoint_file}")
    print("="*60 + "\n")
    
    # 创建runner并评估
    runner = Runner.from_cfg(cfg)
    runner.load_checkpoint(checkpoint_file)
    
    # 评估
    metrics = runner.test()
    
    print("\n" + "="*60)
    print("评估完成!")
    print("="*60)
    
    # 打印结果
    if metrics:
        print("\n精度指标:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
    
    return metrics


def test_speed(config_file, checkpoint_file, iterations=100, device='cuda:0'):
    """
    测试Faster R-CNN推理速度
    
    Args:
        config_file: 配置文件
        checkpoint_file: 权重文件
        iterations: 测试迭代次数
        device: 设备
    """
    
    try:
        from mmdet.apis import init_detector, inference_detector
        import torch
    except ImportError:
        print("请先安装MMDetection")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("速度测试")
    print("="*60)
    
    # 初始化模型
    print("加载模型...")
    model = init_detector(config_file, checkpoint_file, device=device)
    
    # 创建随机输入
    dummy_input = torch.randn(1, 3, 720, 1280).to(device)
    
    # 预热
    print("预热中...")
    for _ in range(10):
        with torch.no_grad():
            _ = model.test_step({'inputs': dummy_input})
    
    # 测速
    print(f"开始测速 ({iterations}次迭代)...")
    times = []
    
    for i in range(iterations):
        start = time.time()
        with torch.no_grad():
            _ = model.test_step({'inputs': dummy_input})
        torch.cuda.synchronize()
        elapsed = (time.time() - start) * 1000  # ms
        times.append(elapsed)
        
        if (i + 1) % 20 == 0:
            print(f"  进度: {i+1}/{iterations}")
    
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
    
    # 保存结果
    speed_results = {
        'avg_inference_time': float(avg_time),
        'std_time': float(std_time),
        'fps': float(fps),
        'min_time': float(np.min(times)),
        'max_time': float(np.max(times))
    }
    
    with open('speed_results.json', 'w') as f:
        json.dump(speed_results, f, indent=2)
    print(f"\n速度结果已保存: speed_results.json")
    
    return speed_results


def get_model_complexity(config_file, input_shape=(3, 720, 1280)):
    """
    获取模型复杂度 (参数量和FLOPs)
    
    Args:
        config_file: 配置文件
        input_shape: 输入形状 (C, H, W)
    """
    
    try:
        from mmengine.config import Config
        from mmengine.model import revert_sync_batchnorm
        from mmdet.registry import MODELS
        from mmengine.analysis import get_model_complexity_info
    except ImportError:
        print("请先安装MMDetection")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("模型复杂度分析")
    print("="*60)
    
    # 加载配置
    cfg = Config.fromfile(config_file)
    
    # 构建模型
    model = MODELS.build(cfg.model)
    model = revert_sync_batchnorm(model)
    model.eval()
    
    # 分析复杂度
    analysis_results = get_model_complexity_info(
        model,
        input_shape,
        show_table=True,
        show_arch=False
    )
    
    flops = analysis_results['flops_str']
    params = analysis_results['params_str']
    
    print(f"\n参数量: {params}")
    print(f"FLOPs: {flops}")
    print("="*60)
    
    return analysis_results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='评估Faster R-CNN模型')
    parser.add_argument('--config', type=str, required=True,
                       help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='checkpoint文件路径')
    parser.add_argument('--work-dir', type=str, 
                       default='work_dirs/faster_rcnn_eval',
                       help='工作目录')
    parser.add_argument('--test-speed', action='store_true',
                       help='测试推理速度')
    parser.add_argument('--complexity', action='store_true',
                       help='分析模型复杂度')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='设备')
    
    args = parser.parse_args()
    
    # 评估模型
    metrics = evaluate_faster_rcnn(
        config_file=args.config,
        checkpoint_file=args.checkpoint,
        work_dir=args.work_dir
    )
    
    # 速度测试
    if args.test_speed:
        test_speed(
            config_file=args.config,
            checkpoint_file=args.checkpoint,
            device=args.device
        )
    
    # 复杂度分析
    if args.complexity:
        get_model_complexity(args.config)
