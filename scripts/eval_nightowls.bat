@echo off
REM Windows评估脚本 - PP-YOLOE+ NightOwls评估

echo ========================================
echo   PP-YOLOE+ NightOwls评估脚本
echo ========================================
echo.

cd /d "%~dp0\.."

REM 请修改以下路径为您的模型权重路径
set MODEL_PATH=output/ppyoloe_plus_crn_m_80e_nightowls/model_final.pdparams

if not exist "%MODEL_PATH%" (
    echo 错误: 模型文件不存在: %MODEL_PATH%
    echo 请先训练模型或修改MODEL_PATH变量
    pause
    exit /b 1
)

echo 开始评估...
python tools/eval.py ^
    -c configs/ppyoloe_plus_crn_m_80e_nightowls.yml ^
    -o weights=%MODEL_PATH%

echo.
echo 评估完成！
pause
