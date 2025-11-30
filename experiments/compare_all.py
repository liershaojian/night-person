"""
一键对比所有模型的性能
自动加载三个模型的评估结果并生成对比可视化
"""

import json
import os
from pathlib import Path
from visualize_comparison import ComparisonVisualizer


def find_latest_results(experiments_dir='experiments'):
    """自动查找最新的评估结果文件"""
    
    results = {
        'ppyoloe': None,
        'yolov5': None,
        'faster_rcnn': None
    }
    
    # PP-YOLOE+结果
    ppyoloe_dir = Path(experiments_dir).parent / 'tools'
    for pattern in ['metrics_ppyoloe*.json', 'eval_results*.json']:
        files = list(ppyoloe_dir.glob(pattern))
        if files:
            results['ppyoloe'] = str(max(files, key=os.path.getctime))
            break
    
    # YOLOv5结果
    yolov5_dir = Path(experiments_dir) / 'yolov5s'
    for pattern in ['metrics_yolov5*.json', 'eval_results*.json']:
        files = list(yolov5_dir.glob(pattern))
        if files:
            results['yolov5'] = str(max(files, key=os.path.getctime))
            break
    
    # Faster R-CNN结果
    faster_rcnn_dir = Path(experiments_dir) / 'faster_rcnn'
    for pattern in ['metrics_faster_rcnn*.json', 'eval_results*.json']:
        files = list(faster_rcnn_dir.glob(pattern))
        if files:
            results['faster_rcnn'] = str(max(files, key=os.path.getctime))
            break
    
    return results


def compare_all_models(ppyoloe_file=None, yolov5_file=None, 
                      faster_rcnn_file=None, output_dir='comparison_results'):
    """
    对比所有模型性能
    
    Args:
        ppyoloe_file: PP-YOLOE+结果文件
        yolov5_file: YOLOv5结果文件
        faster_rcnn_file: Faster R-CNN结果文件
        output_dir: 输出目录
    """
    
    # 自动查找结果文件
    if not all([ppyoloe_file, yolov5_file, faster_rcnn_file]):
        print("自动查找最新的评估结果...")
        results = find_latest_results()
        
        ppyoloe_file = ppyoloe_file or results['ppyoloe']
        yolov5_file = yolov5_file or results['yolov5']
        faster_rcnn_file = faster_rcnn_file or results['faster_rcnn']
    
    # 验证文件存在
    missing = []
    if not ppyoloe_file or not os.path.exists(ppyoloe_file):
        missing.append('PP-YOLOE+')
    if not yolov5_file or not os.path.exists(yolov5_file):
        missing.append('YOLOv5s')
    if not faster_rcnn_file or not os.path.exists(faster_rcnn_file):
        missing.append('Faster R-CNN')
    
    if missing:
        print(f"\n错误: 缺少以下模型的评估结果: {', '.join(missing)}")
        print("\n请先运行各模型的评估脚本:")
        print("  1. PP-YOLOE+: python tools/eval.py ...")
        print("  2. YOLOv5s: python experiments/yolov5s/eval_yolov5.py ...")
        print("  3. Faster R-CNN: python experiments/faster_rcnn/eval_faster_rcnn.py ...")
        return
    
    print("\n" + "="*60)
    print("三模型性能对比分析")
    print("="*60)
    print(f"PP-YOLOE+: {ppyoloe_file}")
    print(f"YOLOv5s: {yolov5_file}")
    print(f"Faster R-CNN: {faster_rcnn_file}")
    print(f"输出目录: {output_dir}")
    print("="*60)
    
    # 创建可视化器
    visualizer = ComparisonVisualizer(output_dir)
    
    # 加载指标
    visualizer.load_metrics(ppyoloe_file, yolov5_file, faster_rcnn_file)
    
    # 生成所有可视化
    visualizer.generate_all_visualizations()
    
    print("\n" + "="*60)
    print("对比分析完成!")
    print("="*60)
    print(f"\n查看结果: {output_dir}/")
    print("  - accuracy_comparison.png")
    print("  - speed_comparison.png")
    print("  - radar_comparison.png")
    print("  - accuracy_speed_tradeoff.png")
    print("  - comparison_table.csv")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='一键对比所有模型')
    parser.add_argument('--ppyoloe', type=str, default=None,
                       help='PP-YOLOE+结果文件 (可选，自动查找)')
    parser.add_argument('--yolov5', type=str, default=None,
                       help='YOLOv5结果文件 (可选，自动查找)')
    parser.add_argument('--faster-rcnn', type=str, default=None,
                       help='Faster R-CNN结果文件 (可选，自动查找)')
    parser.add_argument('--output-dir', type=str, default='comparison_results',
                       help='输出目录')
    
    args = parser.parse_args()
    
    # 执行对比
    compare_all_models(
        ppyoloe_file=args.ppyoloe,
        yolov5_file=args.yolov5,
        faster_rcnn_file=args.faster_rcnn,
        output_dir=args.output_dir
    )
