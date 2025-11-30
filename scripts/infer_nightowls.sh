#!/bin/bash
# Linux推理脚本 - PP-YOLOE+ NightOwls推理

echo "========================================"
echo "  PP-YOLOE+ NightOwls推理脚本"
echo "========================================"
echo ""

cd "$(dirname "$0")/.."

# 请修改以下路径
MODEL_PATH="output/ppyoloe_plus_crn_m_80e_nightowls/model_final.pdparams"
IMAGE_DIR="dataset/nightowls/images/val"
OUTPUT_DIR="output/inference_results"

if [ ! -f "$MODEL_PATH" ]; then
    echo "错误: 模型文件不存在: $MODEL_PATH"
    echo "请先训练模型或修改MODEL_PATH变量"
    exit 1
fi

if [ ! -d "$IMAGE_DIR" ]; then
    echo "错误: 图片目录不存在: $IMAGE_DIR"
    echo "请修改IMAGE_DIR变量"
    exit 1
fi

echo "开始推理..."
python3 tools/infer.py \
    -c configs/ppyoloe_plus_crn_m_80e_nightowls.yml \
    -o weights=$MODEL_PATH \
    --infer_dir=$IMAGE_DIR \
    --output_dir=$OUTPUT_DIR \
    --draw_threshold=0.5

echo ""
echo "推理完成！"
echo "结果保存在 $OUTPUT_DIR 目录"
