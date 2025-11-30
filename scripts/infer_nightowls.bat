@echo off
REM Windows推理脚本 - PP-YOLOE+ NightOwls推理

echo ========================================
echo   PP-YOLOE+ NightOwls推理脚本
echo ========================================
echo.

cd /d "%~dp0\.."

REM 请修改以下路径
set MODEL_PATH=output/ppyoloe_plus_crn_m_80e_nightowls/model_final.pdparams
set IMAGE_DIR=dataset/nightowls/images/val
set OUTPUT_DIR=output/inference_results

if not exist "%MODEL_PATH%" (
    echo 错误: 模型文件不存在: %MODEL_PATH%
    echo 请先训练模型或修改MODEL_PATH变量
    pause
    exit /b 1
)

if not exist "%IMAGE_DIR%" (
    echo 错误: 图片目录不存在: %IMAGE_DIR%
    echo 请修改IMAGE_DIR变量
    pause
    exit /b 1
)

echo 开始推理...
python tools/infer.py ^
    -c configs/ppyoloe_plus_crn_m_80e_nightowls.yml ^
    -o weights=%MODEL_PATH% ^
    --infer_dir=%IMAGE_DIR% ^
    --output_dir=%OUTPUT_DIR% ^
    --draw_threshold=0.5

echo.
echo 推理完成！
echo 结果保存在 %OUTPUT_DIR% 目录
pause
