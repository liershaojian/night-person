@echo off
echo ========================================
echo   安装 Web App 所有依赖
echo ========================================
echo.

echo 安装中...
pip install flask werkzeug opencv-python numpy pillow pyyaml scipy shapely pycocotools cython typeguard -i https://pypi.tuna.tsinghua.edu.cn/simple

echo.
echo ========================================
echo   安装完成，重新测试
echo ========================================
echo.

cd web_app
python test_integration.py

pause
