@echo off
echo 安装 cublas...
pip install nvidia-cublas-cu11 -i https://pypi.tuna.tsinghua.edu.cn/simple

echo.
echo 配置路径并测试...
set PATH=%CONDA_PREFIX%\Lib\site-packages\nvidia\cudnn\bin;%CONDA_PREFIX%\Lib\site-packages\nvidia\cublas\bin;%PATH%

cd web_app
python test_integration.py

pause
