@echo off
REM Faster R-CNN训练脚本 - Windows版本
REM 使用MMDetection框架

REM 激活conda环境(如果使用)
REM call conda activate mmdet

REM 设置GPU
set CUDA_VISIBLE_DEVICES=0

REM 配置文件路径
set CONFIG=faster_rcnn_r50_fpn_nightowls.py

REM 工作目录
set WORK_DIR=work_dirs\faster_rcnn_nightowls

REM 训练
python -m torch.distributed.launch ^
    --nproc_per_node=1 ^
    --master_port=29500 ^
    tools\train.py ^
    %CONFIG% ^
    --work-dir %WORK_DIR% ^
    --launcher pytorch

echo 训练完成！模型保存在: %WORK_DIR%
pause
