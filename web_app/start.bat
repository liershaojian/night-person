@echo off
REM Windows启动脚本 - NightOwls Web检测系统

echo ========================================
echo   NightOwls夜间行人检测Web系统
echo ========================================
echo.

REM 检查Python
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [错误] 未找到Python! 请先安装Python 3.7+
    pause
    exit /b 1
)

echo [1/4] 检查依赖...
pip show flask >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [安装] Flask未安装，正在安装依赖...
    pip install flask werkzeug
)

echo [2/4] 检查模型文件...
if not exist "..\output\ppyoloe_plus_crn_m_80e_nightowls\best_model.pdparams" (
    echo [警告] 模型文件不存在!
    echo 请先训练模型或下载预训练模型到:
    echo   ..\output\ppyoloe_plus_crn_m_80e_nightowls\best_model.pdparams
    echo.
    set /p continue="是否继续启动? (y/n): "
    if /i not "%continue%"=="y" (
        exit /b 1
    )
)

echo [3/4] 创建必要目录...
if not exist "static\uploads" mkdir static\uploads
if not exist "static\results" mkdir static\results

echo [4/4] 启动Web服务器...
echo.
echo ========================================
echo   服务器启动中...
echo   访问地址: http://localhost:5000
echo   按 Ctrl+C 停止服务器
echo ========================================
echo.

python app.py

pause
