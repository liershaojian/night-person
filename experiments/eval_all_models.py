"""
统一评估接口 - 评估三个模型在NightOwls数据集上的性能
支持PP-YOLOE+、YOLOv5s、Faster R-CNN
"""

import json
import os
import sys
import time
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm


class ModelEvaluator:
    """模型评估基类"""
    
    def __init__(self, model_name, config_path, weights_path, device='gpu'):
        self.model_name = model_name
        self.config_path = config_path
        self.weights_path = weights_path
        self.device = device
        self.model = None
        
    def load_model(self):
        """加载模型 - 子类实现"""
        raise NotImplementedError
        
    def predict(self, image_path):
        """推理单张图片 - 子类实现
        
        Returns:
            list: [{'bbox': [x1,y1,x2,y2], 'score': float, 'category_id': int}, ...]
        """
        raise NotImplementedError
        
    def evaluate(self, image_dir, anno_file, score_thr=0.5):
        """评估模型性能"""
        # 加载模型
        print(f"加载 {self.model_name} 模型...")
        self.load_model()
        
        # 读取标注
        with open(anno_file, 'r') as f:
            coco_data = json.load(f)
        
        images = {img['id']: img for img in coco_data['images']}
        
        # 推理所有图片
        results = []
        inference_times = []
        
        print(f"开始推理 {len(images)} 张图片...")
        for img_id, img_info in tqdm(images.items()):
            img_path = os.path.join(image_dir, img_info['file_name'])
            
            # 推理并计时
            start_time = time.time()
            detections = self.predict(img_path)
            inference_time = (time.time() - start_time) * 1000  # ms
            inference_times.append(inference_time)
            
            # 过滤低置信度结果
            for det in detections:
                if det['score'] >= score_thr:
                    results.append({
                        'image_id': img_id,
                        'category_id': det['category_id'],
                        'bbox': det['bbox'],
                        'score': det['score']
                    })
        
        # 计算速度指标
        avg_time = np.mean(inference_times)
        fps = 1000.0 / avg_time
        
        print(f"\n速度指标:")
        print(f"  平均推理时间: {avg_time:.2f} ms")
        print(f"  FPS: {fps:.2f}")
        
        return results, {
            'avg_inference_time': avg_time,
            'fps': fps
        }


class PPYOLOEPlusEvaluator(ModelEvaluator):
    """PP-YOLOE+ 评估器"""
    
    def load_model(self):
        """加载PaddleDetection模型"""
        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        
        import paddle
        from new.ppdet.core.workspace import load_config, merge_config
        from new.ppdet.engine import Trainer
        
        # 加载配置
        self.cfg = load_config(self.config_path)
        merge_config({'use_gpu': self.device == 'gpu'})
        merge_config({'weights': self.weights_path})
        
        # 创建trainer
        self.trainer = Trainer(self.cfg, mode='test')
        self.trainer.load_weights(self.weights_path)
        self.trainer.model.eval()
        
        print(f"✓ PP-YOLOE+ 模型加载完成")
    
    def predict(self, image_path):
        """PP-YOLOE+ 推理"""
        import cv2
        
        # 读取图片
        image = cv2.imread(image_path)
        
        # 这里需要根据实际的PaddleDetection推理接口调整
        # 简化示例
        results = []
        
        # TODO: 调用实际的推理方法
        # outputs = self.trainer.predict(image)
        
        return results


class YOLOv5Evaluator(ModelEvaluator):
    """YOLOv5 评估器"""
    
    def load_model(self):
        """加载YOLOv5模型"""
        import torch
        
        # 加载YOLOv5模型
        self.model = torch.hub.load('ultralytics/yolov5', 'custom', 
                                    path=self.weights_path, force_reload=False)
        
        if self.device == 'gpu':
            self.model.cuda()
        else:
            self.model.cpu()
        
        self.model.conf = 0.001  # 置信度阈值(在评估时设置很低，后续过滤)
        self.model.iou = 0.45    # NMS IoU阈值
        
        print(f"✓ YOLOv5 模型加载完成")
    
    def predict(self, image_path):
        """YOLOv5 推理"""
        # 推理
        results_obj = self.model(image_path)
        
        # 解析结果
        detections = []
        for *xyxy, conf, cls in results_obj.xyxy[0].cpu().numpy():
            x1, y1, x2, y2 = xyxy
            w = x2 - x1
            h = y2 - y1
            
            detections.append({
                'bbox': [float(x1), float(y1), float(w), float(h)],  # COCO格式
                'score': float(conf),
                'category_id': 1  # pedestrian
            })
        
        return detections


class FasterRCNNEvaluator(ModelEvaluator):
    """Faster R-CNN 评估器"""
    
    def load_model(self):
        """加载MMDetection模型"""
        from mmdet.apis import init_detector
        
        # 初始化模型
        device = 'cuda:0' if self.device == 'gpu' else 'cpu'
        self.model = init_detector(self.config_path, self.weights_path, device=device)
        
        print(f"✓ Faster R-CNN 模型加载完成")
    
    def predict(self, image_path):
        """Faster R-CNN 推理"""
        from mmdet.apis import inference_detector
        
        # 推理
        result = inference_detector(self.model, image_path)
        
        # 解析结果 (MMDet 3.x版本)
        detections = []
        if hasattr(result, 'pred_instances'):
            pred_instances = result.pred_instances
            bboxes = pred_instances.bboxes.cpu().numpy()
            scores = pred_instances.scores.cpu().numpy()
            labels = pred_instances.labels.cpu().numpy()
            
            for bbox, score, label in zip(bboxes, scores, labels):
                x1, y1, x2, y2 = bbox
                w = x2 - x1
                h = y2 - y1
                
                detections.append({
                    'bbox': [float(x1), float(y1), float(w), float(h)],
                    'score': float(score),
                    'category_id': 1  # pedestrian
                })
        
        return detections


def compute_coco_metrics(results, anno_file):
    """
    使用COCO API计算评估指标
    
    Returns:
        dict: 包含所有COCO指标的字典
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    
    # 加载ground truth
    coco_gt = COCO(anno_file)
    
    # 加载检测结果
    coco_dt = coco_gt.loadRes(results)
    
    # 评估
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    # 提取指标
    metrics = {
        'mAP@[0.5:0.95]': coco_eval.stats[0],
        'mAP@0.5': coco_eval.stats[1],
        'mAP@0.75': coco_eval.stats[2],
        'mAP@small': coco_eval.stats[3],
        'mAP@medium': coco_eval.stats[4],
        'mAP@large': coco_eval.stats[5],
        'AR@1': coco_eval.stats[6],
        'AR@10': coco_eval.stats[7],
        'AR@100': coco_eval.stats[8],
        'AR@small': coco_eval.stats[9],
        'AR@medium': coco_eval.stats[10],
        'AR@large': coco_eval.stats[11],
    }
    
    return metrics


def evaluate_model(model_type, config_path, weights_path, 
                   image_dir, anno_file, device='gpu', score_thr=0.5):
    """
    评估指定模型
    
    Args:
        model_type: 'ppyoloe', 'yolov5', 'faster_rcnn'
        config_path: 配置文件路径
        weights_path: 权重文件路径
        image_dir: 图片目录
        anno_file: COCO标注文件
        device: 'gpu' or 'cpu'
        score_thr: 检测阈值
    """
    # 创建评估器
    if model_type == 'ppyoloe':
        evaluator = PPYOLOEPlusEvaluator('PP-YOLOE+', config_path, weights_path, device)
    elif model_type == 'yolov5':
        evaluator = YOLOv5Evaluator('YOLOv5s', config_path, weights_path, device)
    elif model_type == 'faster_rcnn':
        evaluator = FasterRCNNEvaluator('Faster R-CNN', config_path, weights_path, device)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    # 推理并获取结果
    results, speed_metrics = evaluator.evaluate(image_dir, anno_file, score_thr)
    
    # 保存检测结果
    result_file = f'results_{model_type}.json'
    with open(result_file, 'w') as f:
        json.dump(results, f)
    print(f"检测结果已保存: {result_file}")
    
    # 计算COCO指标
    print(f"\n计算精度指标...")
    accuracy_metrics = compute_coco_metrics(results, anno_file)
    
    # 合并所有指标
    all_metrics = {
        'model': evaluator.model_name,
        'accuracy': accuracy_metrics,
        'speed': speed_metrics
    }
    
    # 保存评估结果
    metrics_file = f'metrics_{model_type}.json'
    with open(metrics_file, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"评估指标已保存: {metrics_file}")
    
    return all_metrics


def main():
    parser = argparse.ArgumentParser(description='统一评估接口')
    parser.add_argument('--model', type=str, required=True,
                       choices=['ppyoloe', 'yolov5', 'faster_rcnn'],
                       help='模型类型')
    parser.add_argument('--config', type=str, required=True,
                       help='配置文件路径')
    parser.add_argument('--weights', type=str, required=True,
                       help='权重文件路径')
    parser.add_argument('--image-dir', type=str, required=True,
                       help='图片目录')
    parser.add_argument('--anno-file', type=str, required=True,
                       help='COCO标注文件')
    parser.add_argument('--device', type=str, default='gpu',
                       choices=['gpu', 'cpu'],
                       help='运行设备')
    parser.add_argument('--score-thr', type=float, default=0.5,
                       help='检测阈值')
    
    args = parser.parse_args()
    
    # 评估模型
    metrics = evaluate_model(
        model_type=args.model,
        config_path=args.config,
        weights_path=args.weights,
        image_dir=args.image_dir,
        anno_file=args.anno_file,
        device=args.device,
        score_thr=args.score_thr
    )
    
    # 打印结果摘要
    print("\n" + "="*60)
    print(f"{metrics['model']} 评估结果")
    print("="*60)
    print(f"mAP@[0.5:0.95]: {metrics['accuracy']['mAP@[0.5:0.95]']:.4f}")
    print(f"mAP@0.5: {metrics['accuracy']['mAP@0.5']:.4f}")
    print(f"mAP@0.75: {metrics['accuracy']['mAP@0.75']:.4f}")
    print(f"FPS: {metrics['speed']['fps']:.2f}")
    print(f"推理时间: {metrics['speed']['avg_inference_time']:.2f} ms")
    print("="*60)


if __name__ == '__main__':
    main()
