#!/bin/bash
# Convert static 320x320 YOLOv8n ONNX -> SG2002 (cv181x) INT8 .cvimodel inside Sophgo tpu-mlir Docker.
# Usage (inside tpu-mlir container mounted at /workspace):
#   bash rl_vision/tools/convert_yolo_to_cvimodel.sh \
#     rl_vision/models/rm2027_yolo_320.onnx \
#     datasets/rm2027_yolo_final_train/images/val \
#     rl_vision/models/rm2027_yolo_320_int8.cvimodel
set -euo pipefail

ONNX_IN="${1:-rl_vision/models/rm2027_yolo_320.onnx}"
CALIB_DIR="${2:-datasets/rm2027_yolo_final_train/images/val}"
OUT_CVI="${3:-rl_vision/models/rm2027_yolo_320_int8.cvimodel}"
WORK_DIR="/tmp/rm2027_tpu_build"
mkdir -p "$WORK_DIR"

model_transform.py \
  --model_name rm2027_yolo_320 \
  --model_def "$ONNX_IN" \
  --input_shapes '[[1,3,320,320]]' \
  --mean 0.0,0.0,0.0 \
  --scale 0.0039216,0.0039216,0.0039216 \
  --keep_aspect_ratio \
  --pixel_format rgb \
  --mlir "$WORK_DIR/rm2027_yolo_320.mlir"

run_calibration.py "$WORK_DIR/rm2027_yolo_320.mlir" \
  --dataset "$CALIB_DIR" \
  --input_num 100 \
  -o "$WORK_DIR/rm2027_yolo_320_cali_table"

model_deploy.py \
  --mlir "$WORK_DIR/rm2027_yolo_320.mlir" \
  --quantize INT8 \
  --calibration_table "$WORK_DIR/rm2027_yolo_320_cali_table" \
  --processor cv181x \
  --model "$OUT_CVI"

ls -lh "$OUT_CVI"
echo "CVIMODEL_EXPORT_OK -> $OUT_CVI"
