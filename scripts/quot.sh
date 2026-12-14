#!/bin/sh
set -e

cd "$(dirname "$0")/.."

# Run with: sh scripts/quot.sh
# Relative paths are resolved from the project root.

# Model settings: use the configuration that matches the checkpoint.
CONFIG="configs/vitb_384_isaid.yaml"
WEIGHTS="outputs/pcs_isaid/model_final.pth"
RSIB_CKPT="pretrained/RSIB.pth"

# Target dataset: CLASS_JSON and DATASET_NAME must use the same class order.
CLASS_JSON="datasets/iSAID.json"
DATASET_NAME="iSAID_all_sem_seg"

# Replace these paths with one image and its paired indexed mask.
# Mask labels must follow CLASS_JSON order, starting at 0 (255 is ignored).
IMG="/path/to/iSAID/imgs/sample.png"
MASK="/path/to/iSAID/D2masks/sample.png"
OUTPUT_DIR="outputs/quot/iSAID"

# Export all classes; use --classes "ship" "harbor" to select specific classes.
python demo/export_quot_visualization.py \
  --config-file "$CONFIG" \
  --weights "$WEIGHTS" \
  --rsib-ckpt "$RSIB_CKPT" \
  --class-json "$CLASS_JSON" \
  --dataset-name "$DATASET_NAME" \
  --image "$IMG" \
  --mask "$MASK" \
  --all-classes \
  --output-dir "$OUTPUT_DIR"

# Plot the exported responses without rerunning the model.
python demo/plot_quot_visualization.py \
  --input-dir "$OUTPUT_DIR" \
  --output "$OUTPUT_DIR/quot_before_after.png"
