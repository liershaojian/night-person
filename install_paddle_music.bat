@echo off
echo ========================================
echo   在 music 环境安装 PaddlePaddle GPU
echo ========================================
echo.

echo [1/3] 安装 PaddlePaddle GPU 版本...
pip install paddlepaddle-gpu -i https://pypi.tuna.tsinghua.edu.cn/simple

echo.
echo [2/3] 安装 cuDNN 8.9...
pip install nvidia-cudnn-cu11==8.9.4.25 -i https://pypi.tuna.tsinghua.edu.cn/simple

echo.
echo [3/3] 验证安装...
python -c "import paddle; print('PaddlePaddle:', paddle.__version__); print('CUDA:', paddle.is_compiled_with_cuda())"

echo.
echo ========================================
echo   安装完成！
echo ========================================
pause
