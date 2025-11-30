#!/bin/bash
# 环境检查脚本 - Linux/macOS

echo "========================================"
echo "       环境检查脚本"
echo "========================================"
echo ""

# 检查Python版本
echo "检查Python版本..."
python_version=$(python3 --version 2>&1)
echo "✓ $python_version"
echo ""

# 检查必需的Python包
echo "检查Python依赖包..."
packages=("paddle" "cv2" "yaml" "numpy" "PIL")

for package in "${packages[@]}"; do
    python3 -c "import $package" 2>/dev/null
    if [ $? -eq 0 ]; then
        echo "✓ $package 已安装"
    else
        echo "✗ $package 未安装"
    fi
done

echo ""
echo "检查完成！"
echo "如有缺失，请运行: pip install -r requirements.txt"
