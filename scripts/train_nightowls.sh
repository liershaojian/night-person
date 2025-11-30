#!/bin/bash
# Linux训练脚本 - PP-YOLOE+ NightOwls训练

echo "========================================"
echo "  PP-YOLOE+ NightOwls训练脚本"
echo "========================================"
echo ""

cd "$(dirname "$0")/.."

echo "开始训练..."
python3 tools/train.py \
    -c configs/ppyoloe_plus_crn_m_80e_nightowls.yml \
    --eval \
    --use_vdl=True \
    --vdl_log_dir=vdl_dir/scalar

echo ""
echo "训练完成！"
echo "模型保存在 output/ 目录"
