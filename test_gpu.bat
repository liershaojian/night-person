@echo off
echo 测试 GPU 和 cuDNN 配置
echo.
python -c "import paddle; print('PaddlePaddle版本:', paddle.__version__); print('CUDA支持:', paddle.is_compiled_with_cuda())"
echo.
pause
