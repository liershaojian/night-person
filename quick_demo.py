#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速演示脚本
使用预训练COCO权重对夜间图像进行推理演示
"""

import os
import sys
from pathlib import Path
import cv2
import numpy as np

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 60)
print(" PP-YOLOE+ 快速演示")
print("=" * 60)
print()

# 检查权重文件
weight_path = Path("weights/ppyoloe_plus_crn_m_80e_coco.pdparams")
if not weight_path.exists():
    print("错误: 权重文件不存在!")
    print(f"请先运行: python download_weights.py 1")
    sys.exit(1)

print(f"✓ 权重文件: {weight_path}")

# 检查测试图像
test_images = list(Path("dataset/nightowls/images/val").glob("*.png"))[:5] if Path("dataset/nightowls/images/val").exists() else []

if not test_images:
    print("警告: 未找到NightOwls测试图像")
    print("将使用任意图像进行演示（可能检测效果不佳）")
    print()
    
    # 创建一个演示图像
    demo_dir = Path("demo_images")
    demo_dir.mkdir(exist_ok=True)
    
    # 创建一个简单的演示图（黑色背景，模拟夜间）
    demo_img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(demo_img, "Night Scene Demo", (150, 240), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    demo_path = demo_dir / "demo_night.jpg"
    cv2.imwrite(str(demo_path), demo_img)
    test_images = [demo_path]
    print(f"✓ 创建演示图像: {demo_path}")
else:
    print(f"✓ 找到 {len(test_images)} 张测试图像")

print()
print("开始推理...")
print()

# 构建推理命令
output_dir = Path("output/demo_results")
output_dir.mkdir(parents=True, exist_ok=True)

infer_img = str(test_images[0])

cmd = f'python tools/infer.py -c configs/ppyoloe_plus_crn_m_80e_nightowls.yml -o weights={weight_path} --infer_img={infer_img} --output_dir={output_dir} --draw_threshold=0.3'

print(f"执行命令:")
print(f"  {cmd}")
print()

os.system(cmd)

print()
print("=" * 60)
print("演示完成！")
print(f"结果保存在: {output_dir}")
print()
print("查看结果图像:")
result_files = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.png"))
for f in result_files:
    print(f"  - {f}")
print("=" * 60)
