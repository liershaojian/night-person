"""
Faster R-CNN训练脚本 - NightOwls夜间行人检测
使用MMDetection框架
"""

import os
import sys
from pathlib import Path


def train_faster_rcnn(config_file, work_dir='work_dirs/faster_rcnn_nightowls',
                      resume_from=None, seed=0, deterministic=False,
                      launcher='none', gpus=1):
    """
    训练Faster R-CNN模型
    
    Args:
        config_file: 配置文件路径
        work_dir: 工作目录
        resume_from: 恢复训练的checkpoint
        seed: 随机种子
        deterministic: 是否使用确定性算法
        launcher: 启动器类型 ('none', 'pytorch', 'slurm')
        gpus: GPU数量
    """
    
    try:
        from mmengine.config import Config
        from mmengine.runner import Runner
    except ImportError:
        print("请先安装MMDetection:")
        print("pip install mmdet")
        sys.exit(1)
    
    # 加载配置
    cfg = Config.fromfile(config_file)
    
    # 设置工作目录
    cfg.work_dir = work_dir
    
    # 设置随机种子
    if seed is not None:
        cfg.seed = seed
        cfg.deterministic = deterministic
    
    # 恢复训练
    if resume_from is not None:
        cfg.resume = True
        cfg.load_from = resume_from
    
    print("\n" + "="*60)
    print("开始训练Faster R-CNN")
    print("="*60)
    print(f"配置文件: {config_file}")
    print(f"工作目录: {work_dir}")
    print(f"GPU数量: {gpus}")
    print("="*60 + "\n")
    
    # 创建runner并开始训练
    runner = Runner.from_cfg(cfg)
    runner.train()
    
    print("\n" + "="*60)
    print("训练完成!")
    print(f"模型保存在: {work_dir}")
    print("="*60)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='训练Faster R-CNN模型')
    parser.add_argument('--config', type=str, 
                       default='faster_rcnn_r50_fpn_nightowls.py',
                       help='配置文件路径')
    parser.add_argument('--work-dir', type=str, 
                       default='work_dirs/faster_rcnn_nightowls',
                       help='工作目录')
    parser.add_argument('--resume-from', type=str, default=None,
                       help='恢复训练的checkpoint路径')
    parser.add_argument('--seed', type=int, default=0,
                       help='随机种子')
    parser.add_argument('--deterministic', action='store_true',
                       help='是否使用确定性算法')
    parser.add_argument('--launcher', type=str, default='none',
                       choices=['none', 'pytorch', 'slurm'],
                       help='启动器类型')
    parser.add_argument('--gpus', type=int, default=1,
                       help='GPU数量')
    
    args = parser.parse_args()
    
    # 训练模型
    train_faster_rcnn(
        config_file=args.config,
        work_dir=args.work_dir,
        resume_from=args.resume_from,
        seed=args.seed,
        deterministic=args.deterministic,
        launcher=args.launcher,
        gpus=args.gpus
    )
