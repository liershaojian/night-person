#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
NightOwls夜间行人检测器
封装PaddleDetection推理功能,供Flask应用调用
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

# 添加项目路径
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

# 自动配置 CUDA 库路径（cuDNN, cuBLAS）
def setup_cuda_paths():
    """自动查找并添加 CUDA 相关库到 PATH"""
    conda_prefix = os.environ.get('CONDA_PREFIX', '')
    if conda_prefix:
        nvidia_paths = [
            os.path.join(conda_prefix, 'Lib', 'site-packages', 'nvidia', 'cudnn', 'bin'),
            os.path.join(conda_prefix, 'Lib', 'site-packages', 'nvidia', 'cublas', 'bin'),
        ]
        for p in nvidia_paths:
            if os.path.exists(p) and p not in os.environ.get('PATH', ''):
                os.environ['PATH'] = p + os.pathsep + os.environ.get('PATH', '')

setup_cuda_paths()

import paddle
from ppdet.core.workspace import load_config, merge_config
from ppdet.engine import Trainer
from ppdet.utils.check import check_gpu, check_version
from ppdet.utils.cli import ArgsParser


class NightOwlsDetector:
    """NightOwls夜间行人检测器"""
    
    def __init__(self, config_path, weights_path, threshold=0.5, use_gpu=True):
        """
        初始化检测器
        
        Args:
            config_path: 配置文件路径
            weights_path: 模型权重路径
            threshold: 检测阈值
            use_gpu: 是否使用GPU
        """
        self.config_path = config_path
        self.weights_path = weights_path
        self.threshold = threshold
        
        # 检查GPU是否真正可用，如果不可用则强制使用CPU
        try:
            if use_gpu and paddle.is_compiled_with_cuda():
                # 尝试初始化CUDA
                paddle.device.set_device('gpu:0')
                self.use_gpu = True
                print("[信息] 尝试使用GPU")
            else:
                self.use_gpu = False
                paddle.device.set_device('cpu')
                print("[信息] 使用CPU模式")
        except Exception as e:
            print(f"[警告] GPU初始化失败: {e}")
            print("[信息] 自动切换到CPU模式")
            self.use_gpu = False
            paddle.device.set_device('cpu')
        
        # 加载配置
        self.cfg = load_config(config_path)
        merge_config({'use_gpu': self.use_gpu})
        merge_config({'weights': weights_path})
        
        # 创建预测器
        self.predictor = None
        self._load_model()
        
        # 类别名称
        self.class_names = ['pedestrian']
        
        # 颜色映射(BGR格式)
        self.colors = {
            'pedestrian': (0, 255, 0)  # 绿色
        }
    
    def _load_model(self):
        """加载模型 - 使用PaddleDetection的Trainer推理模式"""
        try:
            # 检查权重文件
            if not os.path.exists(self.weights_path):
                raise FileNotFoundError(f"权重文件不存在: {self.weights_path}")
            
            # 使用PaddleDetection的Trainer类进行推理
            print("[信息] 使用PaddleDetection Trainer加载模型...")
            self.trainer = Trainer(
                self.cfg,
                mode='test'  # 测试/推理模式
            )
            
            # 加载权重
            self.trainer.load_weights(self.weights_path)
            
            device_info = "GPU" if self.use_gpu else "CPU"
            print(f"[成功] 模型加载成功 ({device_info}模式): {self.weights_path}")
            
        except Exception as e:
            print(f"[错误] 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            raise Exception(f"模型加载失败: {e}")
    
    def detect_image(self, image_path, save_path=None, visualize=True):
        """
        检测单张图片
        
        Args:
            image_path: 输入图片路径
            save_path: 保存路径(可选)
            visualize: 是否可视化结果
            
        Returns:
            dict: 检测结果
                {
                    'boxes': [[x1, y1, x2, y2], ...],
                    'scores': [score1, score2, ...],
                    'labels': [label1, label2, ...],
                    'count': int,
                    'image_path': str (如果visualize=True)
                }
        """
        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图片: {image_path}")
        
        # 图片预处理
        # 这里简化处理,实际应该使用PaddleDetection的数据处理流程
        results = self._inference(image)
        
        # 过滤低置信度结果
        filtered_results = self._filter_results(results)
        
        # 可视化
        if visualize:
            vis_image = self._visualize(image, filtered_results)
            if save_path:
                cv2.imwrite(save_path, vis_image)
                filtered_results['image_path'] = save_path
        
        return filtered_results
    
    def _inference(self, image):
        """
        模型推理 - 直接使用模型forward，不依赖数据集
        
        Args:
            image: OpenCV格式图片 (BGR)
            
        Returns:
            dict: 原始推理结果
        """
        try:
            from ppdet.data.transform import Compose
            from ppdet.core.workspace import create
            
            print("[信息] 开始推理...")
            
            # 获取图像尺寸
            im_shape = np.array([[float(image.shape[0]), float(image.shape[1])]])
            scale_factor = np.array([[1., 1.]])
            
            # 图像预处理
            # RGB转换
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 归一化和resize
            target_size = 640  # PP-YOLOE 默认输入尺寸
            im = cv2.resize(image_rgb, (target_size, target_size))
            im = im.astype(np.float32) / 255.0
            im = im.transpose((2, 0, 1))  # HWC -> CHW
            im = np.expand_dims(im, axis=0)  # 添加batch维度
            
            # 转为Paddle张量
            im_tensor = paddle.to_tensor(im)
            im_shape_tensor = paddle.to_tensor(im_shape)
            scale_factor_tensor = paddle.to_tensor(scale_factor)
            
            # 构建输入
            data = {
                'image': im_tensor,
                'im_shape': im_shape_tensor,
                'scale_factor': scale_factor_tensor
            }
            
            # 模型推理
            self.trainer.model.eval()
            with paddle.no_grad():
                outs = self.trainer.model(data)
            
            # 提取bbox结果
            if 'bbox' in outs:
                bbox = outs['bbox'].numpy()
                print(f"[信息] 推理完成，原始检测: {len(bbox)} 个目标")
                return {'bbox': bbox}
            elif 'bbox_num' in outs:
                bbox_num = outs['bbox_num'].numpy()[0]
                bbox = outs.get('bbox', np.array([])).numpy() if 'bbox' in outs else np.array([])
                print(f"[信息] 推理完成，检测: {bbox_num} 个目标")
                return {'bbox': bbox}
            else:
                print("[警告] 模型输出中没有bbox")
                return {'bbox': np.array([])}
                
        except Exception as e:
            print(f"[错误] 推理失败: {e}")
            import traceback
            traceback.print_exc()
            return {'bbox': np.array([])}
    
    def _filter_results(self, results):
        """
        过滤检测结果
        
        Args:
            results: 原始检测结果
            
        Returns:
            dict: 过滤后的结果
        """
        boxes = []
        scores = []
        labels = []
        
        if 'bbox' in results and len(results['bbox']) > 0:
            raw_count = len(results['bbox'])
            for det in results['bbox']:
                if len(det) >= 6:  # 确保数据完整
                    x1, y1, x2, y2, score, class_id = det[:6]
                    if score >= self.threshold:
                        boxes.append([int(x1), int(y1), int(x2), int(y2)])
                        scores.append(float(score))
                        # 确保class_id在有效范围内
                        cls_idx = int(class_id) if int(class_id) < len(self.class_names) else 0
                        labels.append(self.class_names[cls_idx])
            
            print(f"[信息] 过滤结果: {raw_count} 个原始检测 -> {len(boxes)} 个有效检测 (阈值: {self.threshold})")
        else:
            print("[信息] 无检测结果")
        
        return {
            'boxes': boxes,
            'scores': scores,
            'labels': labels,
            'count': len(boxes)
        }
    
    def _visualize(self, image, results):
        """
        可视化检测结果
        
        Args:
            image: 原始图片
            results: 检测结果
            
        Returns:
            np.ndarray: 可视化后的图片
        """
        vis_image = image.copy()
        
        for box, score, label in zip(results['boxes'], results['scores'], results['labels']):
            x1, y1, x2, y2 = box
            color = self.colors.get(label, (0, 255, 0))
            
            # 绘制边界框
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # 绘制标签
            label_text = f"{label}: {score:.2f}"
            label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            # 标签背景
            cv2.rectangle(vis_image, 
                         (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0], y1),
                         color, -1)
            
            # 标签文字
            cv2.putText(vis_image, label_text,
                       (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (255, 255, 255), 2)
        
        # 添加统计信息
        info_text = f"Detected: {results['count']} pedestrians"
        cv2.putText(vis_image, info_text,
                   (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX,
                   1.0, (0, 255, 0), 2)
        
        return vis_image
    
    def set_threshold(self, threshold):
        """设置检测阈值"""
        self.threshold = threshold


def create_detector(config_path=None, weights_path=None, threshold=0.5):
    """
    创建检测器实例
    
    Args:
        config_path: 配置文件路径
        weights_path: 模型权重路径
        threshold: 检测阈值
        
    Returns:
        NightOwlsDetector: 检测器实例
    """
    project_root = Path(__file__).parent.parent
    
    # 默认路径
    if config_path is None:
        config_path = str(project_root / 'configs' / 'ppyoloe_plus_crn_m_80e_nightowls.yml')
    
    if weights_path is None:
        # 优先使用训练好的模型，其次使用预训练COCO权重
        trained_weights = project_root / 'output' / 'ppyoloe_plus_crn_m_80e_nightowls' / 'best_model.pdparams'
        pretrained_weights = project_root / 'weights' / 'ppyoloe_plus_crn_m_80e_coco.pdparams'
        
        if os.path.exists(trained_weights):
            weights_path = str(trained_weights)
            print(f"[信息] 使用训练权重: {weights_path}")
        elif os.path.exists(pretrained_weights):
            weights_path = str(pretrained_weights)
            print(f"[信息] 使用预训练权重: {weights_path}")
        else:
            raise FileNotFoundError(
                "未找到模型文件！\n"
                f"请确保以下文件之一存在：\n"
                f"  1. {trained_weights} (训练模型)\n"
                f"  2. {pretrained_weights} (预训练模型)\n"
                f"提示: 运行 'python download_weights.py 1' 下载预训练权重"
            )
    
    # 检查文件存在
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"模型文件不存在: {weights_path}")
    
    # 检查GPU可用性，自动检测并使用
    try:
        use_gpu = paddle.is_compiled_with_cuda()
        if use_gpu:
            print("[信息] 检测到GPU支持，将使用GPU加速")
        else:
            print("[信息] 未检测到GPU，使用CPU模式")
    except Exception as e:
        use_gpu = False
        print(f"[警告] GPU检测失败: {e}")
        print("[信息] 降级到CPU模式")
    
    return NightOwlsDetector(config_path, weights_path, threshold, use_gpu)


if __name__ == '__main__':
    # 测试代码
    print("初始化检测器...")
    detector = create_detector()
    print("检测器初始化完成!")
