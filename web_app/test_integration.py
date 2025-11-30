#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
集成测试 - 验证前后端上传、推理、结果展示流程
"""

import sys
from pathlib import Path

# 添加项目路径
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

def test_imports():
    """测试依赖导入"""
    print("\n" + "="*60)
    print("1. 测试依赖导入")
    print("="*60)
    
    try:
        import flask
        print(f"✓ Flask: {flask.__version__}")
    except Exception as e:
        print(f"✗ Flask导入失败: {e}")
        return False
    
    try:
        import paddle
        print(f"✓ PaddlePaddle: {paddle.__version__}")
        print(f"  - CUDA支持: {paddle.is_compiled_with_cuda()}")
        print(f"  - 当前设备: {paddle.get_device()}")
    except Exception as e:
        print(f"✗ PaddlePaddle导入失败: {e}")
        return False
    
    try:
        import cv2
        print(f"✓ OpenCV: {cv2.__version__}")
    except Exception as e:
        print(f"✗ OpenCV导入失败: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy: {np.__version__}")
    except Exception as e:
        print(f"✗ NumPy导入失败: {e}")
        return False
    
    return True


def test_detector_creation():
    """测试检测器创建"""
    print("\n" + "="*60)
    print("2. 测试检测器创建")
    print("="*60)
    
    try:
        from detector import create_detector
        
        print("尝试创建检测器...")
        detector = create_detector()
        print("✓ 检测器创建成功")
        print(f"  - 配置文件: {detector.config_path}")
        print(f"  - 权重文件: {detector.weights_path}")
        print(f"  - 使用GPU: {detector.use_gpu}")
        print(f"  - 检测阈值: {detector.threshold}")
        
        return detector
        
    except Exception as e:
        print(f"✗ 检测器创建失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_file_structure():
    """测试文件结构"""
    print("\n" + "="*60)
    print("3. 测试文件结构")
    print("="*60)
    
    files_to_check = [
        current_dir / 'app.py',
        current_dir / 'detector.py',
        current_dir / 'templates' / 'index.html',
        current_dir / 'static' / 'js' / 'main.js',
        current_dir / 'static' / 'css' / 'style.css',
    ]
    
    all_exists = True
    for file_path in files_to_check:
        if file_path.exists():
            print(f"✓ {file_path.name}")
        else:
            print(f"✗ 缺失: {file_path}")
            all_exists = False
    
    # 检查上传和结果目录
    dirs_to_check = [
        current_dir / 'static' / 'uploads',
        current_dir / 'static' / 'results',
    ]
    
    for dir_path in dirs_to_check:
        if dir_path.exists():
            print(f"✓ {dir_path.name}/ 目录")
        else:
            print(f"! 将创建: {dir_path}")
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"✓ {dir_path.name}/ 已创建")
    
    return all_exists


def test_model_files():
    """测试模型文件"""
    print("\n" + "="*60)
    print("4. 测试模型文件")
    print("="*60)
    
    config_path = project_root / 'configs' / 'ppyoloe_plus_crn_m_80e_nightowls.yml'
    if config_path.exists():
        print(f"✓ 配置文件存在: {config_path.name}")
    else:
        print(f"✗ 配置文件缺失: {config_path}")
        return False
    
    # 检查权重文件
    trained_weights = project_root / 'output' / 'ppyoloe_plus_crn_m_80e_nightowls' / 'best_model.pdparams'
    pretrained_weights = project_root / 'weights' / 'ppyoloe_plus_crn_m_80e_coco.pdparams'
    
    if trained_weights.exists():
        print(f"✓ 训练权重存在: {trained_weights.name}")
        print(f"  路径: {trained_weights}")
    elif pretrained_weights.exists():
        print(f"✓ 预训练权重存在: {pretrained_weights.name}")
        print(f"  路径: {pretrained_weights}")
    else:
        print("✗ 未找到任何权重文件")
        print(f"  训练权重: {trained_weights}")
        print(f"  预训练权重: {pretrained_weights}")
        return False
    
    return True


def test_inference_dummy():
    """测试推理（使用虚拟数据）"""
    print("\n" + "="*60)
    print("5. 测试推理流程")
    print("="*60)
    
    try:
        import numpy as np
        import cv2
        from detector import create_detector
        
        # 创建检测器
        detector = create_detector()
        
        # 创建虚拟图片 (640x480 黑色图片)
        dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # 测试推理
        print("执行虚拟推理测试...")
        results = detector._inference(dummy_image)
        
        print(f"✓ 推理执行成功")
        print(f"  - 返回类型: {type(results)}")
        print(f"  - 包含键: {results.keys()}")
        
        # 测试结果过滤
        filtered = detector._filter_results(results)
        print(f"✓ 结果过滤成功")
        print(f"  - 检测数量: {filtered['count']}")
        
        return True
        
    except Exception as e:
        print(f"✗ 推理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("\n" + "="*60)
    print("  NightOwls Web App 集成测试")
    print("="*60)
    
    results = []
    
    # 1. 测试依赖导入
    results.append(("依赖导入", test_imports()))
    
    # 2. 测试文件结构
    results.append(("文件结构", test_file_structure()))
    
    # 3. 测试模型文件
    results.append(("模型文件", test_model_files()))
    
    # 4. 测试检测器创建
    detector = test_detector_creation()
    results.append(("检测器创建", detector is not None))
    
    # 5. 测试推理（如果检测器创建成功）
    if detector:
        results.append(("推理流程", test_inference_dummy()))
    else:
        results.append(("推理流程", False))
    
    # 汇总结果
    print("\n" + "="*60)
    print("  测试结果汇总")
    print("="*60)
    
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name:20s} {status}")
    
    total = len(results)
    passed = sum(1 for _, r in results if r)
    
    print("\n" + "="*60)
    print(f"总计: {passed}/{total} 通过")
    print("="*60)
    
    if passed == total:
        print("\n✓ 所有测试通过！系统可以正常运行")
        print("\n启动命令:")
        print("  cd web_app")
        print("  python app.py")
        print("\n访问地址: http://localhost:5000")
    else:
        print(f"\n✗ 有 {total - passed} 个测试失败，请检查上述错误信息")
    
    return passed == total


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
