"""
自动检测并配置 cuDNN 路径
"""
import os
import sys
from pathlib import Path

print("="*60)
print("  cuDNN 自动配置工具")
print("="*60)

# 1. 检查是否安装了 nvidia-cudnn
print("\n[1] 检查 nvidia-cudnn 包...")
try:
    import importlib.metadata
    cudnn_packages = [p for p in importlib.metadata.distributions() if 'cudnn' in p.name.lower()]
    if cudnn_packages:
        for pkg in cudnn_packages:
            print(f"  ✓ 已安装: {pkg.name} {pkg.version}")
    else:
        print("  ✗ 未安装 nvidia-cudnn")
        print("\n请运行: pip install nvidia-cudnn-cu11")
        sys.exit(1)
except Exception as e:
    print(f"  ✗ 检查失败: {e}")

# 2. 查找 cuDNN DLL 文件
print("\n[2] 查找 cuDNN 库文件...")
search_paths = [
    Path(sys.prefix),  # conda/python 根目录
    Path(sys.prefix) / "Lib" / "site-packages",
    Path(sys.prefix) / "Library" / "bin",
]

cudnn_dll_paths = []
for base_path in search_paths:
    if base_path.exists():
        # 递归查找 cudnn64_8.dll
        for dll_file in base_path.rglob("cudnn64_8.dll"):
            cudnn_dll_paths.append(dll_file.parent)
            print(f"  ✓ 找到: {dll_file}")

if not cudnn_dll_paths:
    print("  ✗ 未找到 cudnn64_8.dll")
    print("\n可能的解决方案:")
    print("  1. 重新安装: pip uninstall nvidia-cudnn-cu11 && pip install nvidia-cudnn-cu11")
    print("  2. 手动下载 cuDNN 并放到 CUDA 目录")
    sys.exit(1)

# 3. 配置环境变量
print("\n[3] 配置环境变量...")
cudnn_path = str(cudnn_dll_paths[0])
current_path = os.environ.get('PATH', '')

if cudnn_path in current_path:
    print(f"  ✓ PATH 已包含: {cudnn_path}")
else:
    print(f"  ! 需要添加到 PATH: {cudnn_path}")
    
    # 创建批处理脚本
    bat_content = f"""@echo off
echo 添加 cuDNN 到 PATH...
setx PATH "%PATH%;{cudnn_path}"
echo.
echo 完成！请重启终端后生效。
pause
"""
    
    bat_file = Path("add_cudnn_to_path.bat")
    bat_file.write_text(bat_content, encoding='utf-8')
    print(f"\n  ✓ 已生成配置脚本: {bat_file.absolute()}")
    print(f"\n请执行以下操作:")
    print(f"  1. 以管理员身份运行: {bat_file.name}")
    print(f"  2. 或手动添加到系统 PATH: {cudnn_path}")

# 4. 测试
print("\n[4] 当前会话临时测试...")
os.environ['PATH'] = cudnn_path + os.pathsep + current_path

try:
    import paddle
    paddle.device.set_device('gpu:0')
    t = paddle.ones([2, 2])
    print("  ✓ GPU 测试成功！")
    print(f"  - 设备: {paddle.get_device()}")
except Exception as e:
    print(f"  ✗ GPU 测试失败: {e}")
    print("\n  临时解决方案（每次运行前执行）:")
    print(f'  set PATH={cudnn_path};%PATH%')

print("\n" + "="*60)
print("  配置完成")
print("="*60)
