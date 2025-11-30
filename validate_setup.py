#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
环境和文件完整性验证脚本
用于检查new目录是否完整，所有必需文件是否存在
"""

import os
import sys
import json
from pathlib import Path

# 颜色输出
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def print_success(msg):
    print(f"{Colors.GREEN}✓ {msg}{Colors.ENDC}")

def print_error(msg):
    print(f"{Colors.RED}✗ {msg}{Colors.ENDC}")

def print_warning(msg):
    print(f"{Colors.YELLOW}⚠ {msg}{Colors.ENDC}")

def print_info(msg):
    print(f"{Colors.BLUE}ℹ {msg}{Colors.ENDC}")

def print_header(msg):
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.BLUE}{msg:^60}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.ENDC}\n")


def check_file_exists(filepath, description):
    """检查文件是否存在"""
    if os.path.exists(filepath):
        print_success(f"{description}: {filepath}")
        return True
    else:
        print_error(f"{description}缺失: {filepath}")
        return False


def check_directory_exists(dirpath, description):
    """检查目录是否存在"""
    if os.path.isdir(dirpath):
        print_success(f"{description}: {dirpath}")
        return True
    else:
        print_warning(f"{description}不存在: {dirpath}")
        return False


def check_python_environment():
    """检查Python环境"""
    print_header("1. 检查Python环境")
    
    # Python版本
    py_version = sys.version_info
    if py_version.major == 3 and py_version.minor >= 7:
        print_success(f"Python版本: {sys.version.split()[0]}")
    else:
        print_error(f"Python版本过低: {sys.version.split()[0]} (需要3.7+)")
        return False
    
    # 必需的包
    required_packages = [
        'paddle',
        'numpy',
        'PIL',
        'cv2',
        'yaml',
        'tqdm',
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
            print_success(f"已安装: {package}")
        except ImportError:
            print_error(f"未安装: {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print_warning(f"\n缺少的包: {', '.join(missing_packages)}")
        print_info("运行以下命令安装: pip install -r requirements.txt")
        return False
    
    return True


def check_core_files():
    """检查核心文件"""
    print_header("2. 检查核心文件")
    
    core_files = {
        'requirements.txt': '依赖列表',
        'README.md': '项目说明',
        'QUICK_START.md': '快速开始指南',
        'DATASET_PREPARE.md': '数据集准备指南',
        'FILE_LIST.md': '文件清单',
        'check_env.sh': '环境检查脚本',
        'validate_setup.py': '验证脚本',
    }
    
    all_exist = True
    for filename, desc in core_files.items():
        if not check_file_exists(filename, desc):
            all_exist = False
    
    return all_exist


def check_tools_scripts():
    """检查工具脚本"""
    print_header("3. 检查工具脚本")
    
    tools_scripts = {
        'tools/train.py': '训练脚本',
        'tools/eval.py': '评估脚本',
        'tools/infer.py': '推理脚本',
    }
    
    all_exist = True
    for filepath, desc in tools_scripts.items():
        if not check_file_exists(filepath, desc):
            all_exist = False
    
    return all_exist


def check_script_files():
    """检查快捷脚本"""
    print_header("4. 检查快捷脚本")
    
    script_files = {
        'scripts/train_nightowls.sh': 'Linux训练脚本',
        'scripts/train_nightowls.bat': 'Windows训练脚本',
        'scripts/eval_nightowls.sh': 'Linux评估脚本',
        'scripts/eval_nightowls.bat': 'Windows评估脚本',
        'scripts/infer_nightowls.sh': 'Linux推理脚本',
        'scripts/infer_nightowls.bat': 'Windows推理脚本',
    }
    
    all_exist = True
    for filepath, desc in script_files.items():
        if not check_file_exists(filepath, desc):
            all_exist = False
    
    return all_exist


def check_config_files():
    """检查配置文件"""
    print_header("5. 检查配置文件")
    
    config_files = {
        'configs/runtime.yml': '运行时配置',
        'configs/ppyoloe_plus_crn_m_80e_nightowls.yml': 'NightOwls训练配置',
        'configs/_base_/nightowls_detection.yml': 'NightOwls数据集配置',
        'configs/ppyoloe/_base_/ppyoloe_plus_crn.yml': 'PP-YOLOE+模型配置',
        'configs/ppyoloe/_base_/ppyoloe_plus_reader.yml': '数据读取配置',
        'configs/ppyoloe/_base_/optimizer_80e.yml': '优化器配置',
    }
    
    all_exist = True
    for filepath, desc in config_files.items():
        if not check_file_exists(filepath, desc):
            all_exist = False
    
    return all_exist


def check_ppdet_modules():
    """检查ppdet模块"""
    print_header("6. 检查ppdet核心模块")
    
    ppdet_dirs = {
        'ppdet': 'ppdet根目录',
        'ppdet/core': '核心模块',
        'ppdet/data': '数据处理',
        'ppdet/engine': '训练引擎',
        'ppdet/modeling': '模型定义',
        'ppdet/metrics': '评估指标',
        'ppdet/optimizer': '优化器',
        'ppdet/utils': '工具函数',
    }
    
    all_exist = True
    for dirpath, desc in ppdet_dirs.items():
        if not check_directory_exists(dirpath, desc):
            all_exist = False
    
    # 检查关键文件
    key_files = {
        'ppdet/__init__.py': 'ppdet初始化',
        'ppdet/core/workspace.py': '配置加载',
        'ppdet/engine/trainer.py': '训练器',
        'ppdet/modeling/architectures/yolo.py': 'YOLO架构',
    }
    
    for filepath, desc in key_files.items():
        if not check_file_exists(filepath, desc):
            all_exist = False
    
    return all_exist


def check_dataset_structure():
    """检查数据集目录结构"""
    print_header("7. 检查数据集目录")
    
    dataset_dirs = {
        'dataset/nightowls': 'NightOwls数据集根目录',
        'dataset/nightowls/images': '图片目录',
        'dataset/nightowls/images/train': '训练集图片',
        'dataset/nightowls/images/val': '验证集图片',
        'dataset/nightowls/annotations': '标注目录',
    }
    
    has_dirs = True
    for dirpath, desc in dataset_dirs.items():
        if not check_directory_exists(dirpath, desc):
            has_dirs = False
    
    # 检查标注文件
    annotation_files = {
        'dataset/nightowls/annotations/instances_train.json': '训练集标注',
        'dataset/nightowls/annotations/instances_val.json': '验证集标注',
    }
    
    has_annotations = True
    for filepath, desc in annotation_files.items():
        if os.path.exists(filepath):
            print_success(f"{desc}: {filepath}")
            # 验证JSON格式
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if 'images' in data and 'annotations' in data and 'categories' in data:
                        print_info(f"  - 图片数量: {len(data['images'])}")
                        print_info(f"  - 标注数量: {len(data['annotations'])}")
                        print_info(f"  - 类别数量: {len(data['categories'])}")
                    else:
                        print_warning(f"  - JSON格式不完整，缺少必需字段")
            except json.JSONDecodeError:
                print_error(f"  - JSON格式错误")
            except Exception as e:
                print_error(f"  - 读取失败: {e}")
        else:
            print_warning(f"{desc}不存在: {filepath}")
            has_annotations = False
    
    if not has_dirs:
        print_warning("\n数据集目录未完全创建，请参考 DATASET_PREPARE.md 准备数据集")
    if not has_annotations:
        print_warning("数据集标注文件不存在，无法进行训练")
    
    return has_dirs and has_annotations


def check_import_paths():
    """检查import路径是否正确"""
    print_header("8. 验证import路径修改")
    
    files_to_check = [
        'tools/train.py',
        'tools/eval.py',
        'tools/infer.py',
    ]
    
    all_correct = True
    for filepath in files_to_check:
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
                # 检查是否包含new.ppdet
                if 'from new.ppdet' in content or 'import new.ppdet' in content:
                    print_success(f"{filepath}: import路径已修改")
                else:
                    print_error(f"{filepath}: import路径未修改")
                    all_correct = False
        else:
            print_error(f"{filepath}: 文件不存在")
            all_correct = False
    
    return all_correct


def generate_report():
    """生成完整报告"""
    print_header("环境和文件完整性验证报告")
    
    results = {
        'Python环境': check_python_environment(),
        '核心文件': check_core_files(),
        '工具脚本': check_tools_scripts(),
        '快捷脚本': check_script_files(),
        '配置文件': check_config_files(),
        'ppdet模块': check_ppdet_modules(),
        '数据集结构': check_dataset_structure(),
        'import路径': check_import_paths(),
    }
    
    print_header("验证结果汇总")
    
    all_passed = True
    for category, passed in results.items():
        if passed:
            print_success(f"{category}: 通过")
        else:
            print_error(f"{category}: 未通过")
            all_passed = False
    
    print("\n" + "="*60)
    if all_passed:
        print_success(f"\n{'所有检查通过! 环境配置完整，可以开始训练':^54}\n")
        print_info("下一步:")
        print_info("  1. 准备NightOwls数据集 (参考 DATASET_PREPARE.md)")
        print_info("  2. 运行训练: bash scripts/train_nightowls.sh")
        print_info("  3. 查看文档: QUICK_START.md")
    else:
        print_error(f"\n{'部分检查未通过，请解决以上问题':^54}\n")
        print_info("建议:")
        print_info("  1. 安装缺少的Python包: pip install -r requirements.txt")
        print_info("  2. 检查文件是否完整复制")
        print_info("  3. 准备NightOwls数据集")
        print_info("  4. 查看详细文档: FILE_LIST.md")
    print("="*60 + "\n")
    
    return all_passed


if __name__ == '__main__':
    # 切换到脚本所在目录
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    print(f"\n当前工作目录: {os.getcwd()}\n")
    
    # 运行验证
    success = generate_report()
    
    # 返回退出码
    sys.exit(0 if success else 1)
