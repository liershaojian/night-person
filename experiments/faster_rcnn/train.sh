#!/bin/bash

# Faster R-CNN训练脚本
# 使用MMDetection框架

# 激活conda环境(如果使用)
# conda activate mmdet

# 设置GPU
export CUDA_VISIBLE_DEVICES=0

# 配置文件路径
CONFIG="faster_rcnn_r50_fpn_nightowls.py"

# 工作目录
WORK_DIR="./work_dirs/faster_rcnn_nightowls"

# 训练
python -m torch.distributed.launch \
    --nproc_per_node=1 \
    --master_port=29500 \
    $(which mmdetection)/tools/train.py \
    ${CONFIG} \
    --work-dir ${WORK_DIR} \
    --launcher pytorch

echo "训练完成！模型保存在: ${WORK_DIR}"
