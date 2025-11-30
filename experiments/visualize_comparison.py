"""
可视化对比实验结果
生成对比图表、检测结果对比、性能分析等
"""

import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import pandas as pd
from matplotlib import font_manager


# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


class ComparisonVisualizer:
    """对比实验可视化"""
    
    def __init__(self, output_dir='comparison_results'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 设置风格
        sns.set_style("whitegrid")
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        self.models = ['PP-YOLOE+', 'YOLOv5s', 'Faster R-CNN']
    
    def load_metrics(self, ppyoloe_file, yolov5_file, faster_rcnn_file):
        """加载三个模型的评估指标"""
        with open(ppyoloe_file, 'r') as f:
            self.ppyoloe_metrics = json.load(f)
        
        with open(yolov5_file, 'r') as f:
            self.yolov5_metrics = json.load(f)
        
        with open(faster_rcnn_file, 'r') as f:
            self.faster_rcnn_metrics = json.load(f)
        
        self.all_metrics = [
            self.ppyoloe_metrics,
            self.yolov5_metrics,
            self.faster_rcnn_metrics
        ]
    
    def plot_accuracy_comparison(self):
        """绘制精度对比图"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 主要mAP指标对比
        metrics_names = ['mAP@[0.5:0.95]', 'mAP@0.5', 'mAP@0.75']
        values = []
        for metrics in self.all_metrics:
            acc = metrics['accuracy']
            values.append([
                acc['mAP@[0.5:0.95]'],
                acc['mAP@0.5'],
                acc['mAP@0.75']
            ])
        
        x = np.arange(len(metrics_names))
        width = 0.25
        
        for i, (model, vals, color) in enumerate(zip(self.models, values, self.colors)):
            offset = width * (i - 1)
            axes[0].bar(x + offset, vals, width, label=model, color=color, alpha=0.8)
            
            # 添加数值标签
            for j, v in enumerate(vals):
                axes[0].text(j + offset, v + 0.01, f'{v:.3f}', 
                           ha='center', va='bottom', fontsize=9)
        
        axes[0].set_xlabel('评估指标', fontsize=12)
        axes[0].set_ylabel('mAP值', fontsize=12)
        axes[0].set_title('精度对比 - 主要mAP指标', fontsize=14, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(metrics_names)
        axes[0].legend()
        axes[0].set_ylim(0, 1.0)
        axes[0].grid(axis='y', alpha=0.3)
        
        # 不同尺寸目标的mAP对比
        size_metrics = ['mAP@small', 'mAP@medium', 'mAP@large']
        size_values = []
        for metrics in self.all_metrics:
            acc = metrics['accuracy']
            size_values.append([
                acc['mAP@small'],
                acc['mAP@medium'],
                acc['mAP@large']
            ])
        
        x2 = np.arange(len(size_metrics))
        for i, (model, vals, color) in enumerate(zip(self.models, size_values, self.colors)):
            offset = width * (i - 1)
            axes[1].bar(x2 + offset, vals, width, label=model, color=color, alpha=0.8)
            
            for j, v in enumerate(vals):
                axes[1].text(j + offset, v + 0.01, f'{v:.3f}', 
                           ha='center', va='bottom', fontsize=9)
        
        axes[1].set_xlabel('目标尺寸', fontsize=12)
        axes[1].set_ylabel('mAP值', fontsize=12)
        axes[1].set_title('精度对比 - 不同尺寸目标', fontsize=14, fontweight='bold')
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(['小目标', '中目标', '大目标'])
        axes[1].legend()
        axes[1].set_ylim(0, 1.0)
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / 'accuracy_comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 精度对比图已保存: {save_path}")
        plt.close()
    
    def plot_speed_comparison(self):
        """绘制速度对比图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # FPS对比
        fps_values = [m['speed']['fps'] for m in self.all_metrics]
        bars1 = ax1.bar(self.models, fps_values, color=self.colors, alpha=0.8)
        
        # 添加数值标签
        for bar, val in zip(bars1, fps_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax1.set_ylabel('FPS (帧/秒)', fontsize=12)
        ax1.set_title('速度对比 - FPS', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        # 推理时间对比
        time_values = [m['speed']['avg_inference_time'] for m in self.all_metrics]
        bars2 = ax2.bar(self.models, time_values, color=self.colors, alpha=0.8)
        
        for bar, val in zip(bars2, time_values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{val:.1f} ms', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax2.set_ylabel('推理时间 (毫秒)', fontsize=12)
        ax2.set_title('速度对比 - 平均推理时间', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / 'speed_comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 速度对比图已保存: {save_path}")
        plt.close()
    
    def plot_radar_chart(self):
        """绘制雷达图 - 综合性能对比"""
        # 准备数据 (归一化到0-1)
        categories = ['精度\n(mAP@0.5)', '精度\n(mAP@0.75)', '速度\n(FPS)', 
                     '小目标\n检测', '中目标\n检测']
        
        # 提取并归一化数据
        all_values = []
        for metrics in self.all_metrics:
            acc = metrics['accuracy']
            spd = metrics['speed']
            values = [
                acc['mAP@0.5'],
                acc['mAP@0.75'],
                min(spd['fps'] / 100.0, 1.0),  # FPS归一化(假设最大100)
                acc['mAP@small'],
                acc['mAP@medium']
            ]
            all_values.append(values)
        
        # 创建雷达图
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # 闭合
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        for model, values, color in zip(self.models, all_values, self.colors):
            values += values[:1]  # 闭合
            ax.plot(angles, values, 'o-', linewidth=2, label=model, color=color)
            ax.fill(angles, values, alpha=0.15, color=color)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
        ax.grid(True, alpha=0.3)
        
        ax.set_title('综合性能对比 - 雷达图', fontsize=16, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)
        
        plt.tight_layout()
        save_path = self.output_dir / 'radar_comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 雷达图已保存: {save_path}")
        plt.close()
    
    def plot_accuracy_speed_scatter(self):
        """绘制精度-速度散点图"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        map_values = [m['accuracy']['mAP@[0.5:0.95]'] for m in self.all_metrics]
        fps_values = [m['speed']['fps'] for m in self.all_metrics]
        
        # 绘制散点
        for model, map_val, fps_val, color in zip(self.models, map_values, fps_values, self.colors):
            ax.scatter(fps_val, map_val, s=500, alpha=0.6, c=color, 
                      edgecolors='black', linewidth=2, label=model)
            
            # 添加模型名称标签
            ax.annotate(model, (fps_val, map_val), 
                       xytext=(10, 10), textcoords='offset points',
                       fontsize=12, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor=color, alpha=0.3))
        
        ax.set_xlabel('速度 (FPS)', fontsize=14, fontweight='bold')
        ax.set_ylabel('精度 (mAP@[0.5:0.95])', fontsize=14, fontweight='bold')
        ax.set_title('精度-速度权衡分析', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=12)
        
        # 添加理想区域标注
        ax.axhline(y=np.mean(map_values), color='gray', linestyle='--', 
                  alpha=0.5, label='平均精度')
        ax.axvline(x=np.mean(fps_values), color='gray', linestyle='--', 
                  alpha=0.5, label='平均速度')
        
        plt.tight_layout()
        save_path = self.output_dir / 'accuracy_speed_tradeoff.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 精度-速度散点图已保存: {save_path}")
        plt.close()
    
    def create_comparison_table(self):
        """生成对比表格"""
        data = {
            '模型': self.models,
            'mAP@[0.5:0.95]': [f"{m['accuracy']['mAP@[0.5:0.95]']:.4f}" for m in self.all_metrics],
            'mAP@0.5': [f"{m['accuracy']['mAP@0.5']:.4f}" for m in self.all_metrics],
            'mAP@0.75': [f"{m['accuracy']['mAP@0.75']:.4f}" for m in self.all_metrics],
            'FPS': [f"{m['speed']['fps']:.2f}" for m in self.all_metrics],
            '推理时间(ms)': [f"{m['speed']['avg_inference_time']:.2f}" for m in self.all_metrics],
        }
        
        df = pd.DataFrame(data)
        
        # 保存为CSV
        csv_path = self.output_dir / 'comparison_table.csv'
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"✓ 对比表格已保存: {csv_path}")
        
        # 打印表格
        print("\n" + "="*80)
        print("模型性能对比表")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80)
        
        return df
    
    def generate_all_visualizations(self):
        """生成所有可视化图表"""
        print("\n开始生成对比可视化图表...")
        print("-" * 60)
        
        self.plot_accuracy_comparison()
        self.plot_speed_comparison()
        self.plot_radar_chart()
        self.plot_accuracy_speed_scatter()
        self.create_comparison_table()
        
        print("-" * 60)
        print(f"✓ 所有可视化图表已生成，保存在: {self.output_dir}")
        print("\n生成的文件:")
        print("  - accuracy_comparison.png (精度对比)")
        print("  - speed_comparison.png (速度对比)")
        print("  - radar_comparison.png (雷达图)")
        print("  - accuracy_speed_tradeoff.png (精度-速度权衡)")
        print("  - comparison_table.csv (对比表格)")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='可视化对比实验结果')
    parser.add_argument('--ppyoloe', type=str, required=True,
                       help='PP-YOLOE+评估结果文件')
    parser.add_argument('--yolov5', type=str, required=True,
                       help='YOLOv5评估结果文件')
    parser.add_argument('--faster-rcnn', type=str, required=True,
                       help='Faster R-CNN评估结果文件')
    parser.add_argument('--output-dir', type=str, default='comparison_results',
                       help='输出目录')
    
    args = parser.parse_args()
    
    # 创建可视化器
    visualizer = ComparisonVisualizer(args.output_dir)
    
    # 加载指标
    visualizer.load_metrics(args.ppyoloe, args.yolov5, args.faster_rcnn)
    
    # 生成所有可视化
    visualizer.generate_all_visualizations()


if __name__ == '__main__':
    # 示例使用
    # python visualize_comparison.py \
    #     --ppyoloe metrics_ppyoloe.json \
    #     --yolov5 metrics_yolov5.json \
    #     --faster-rcnn metrics_faster_rcnn.json \
    #     --output-dir comparison_results
    
    main()
