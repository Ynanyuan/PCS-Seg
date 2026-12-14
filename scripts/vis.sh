#!/bin/sh
set -e

cd "$(dirname "$0")/.."

# Run with: sh scripts/vis.sh
# Relative paths are resolved from the project root.

# Model settings: use the configuration that matches the checkpoint.
CONFIG="${CONFIG:-configs/vitb_384_isaid.yaml}"
WEIGHTS="${WEIGHTS:-outputs/pcs_isaid/model_final.pth}"
export RSIB_CKPT="${RSIB_CKPT:-pretrained/RSIB.pth}"

# Target dataset: CLASS_JSON and DATASET_NAME must use the same class order.
CLASS_JSON="${CLASS_JSON:-datasets/iSAID.json}"
DATASET_NAME="${DATASET_NAME:-iSAID_all_sem_seg}"
IMAGE_DIR="${IMAGE_DIR:-/path/to/iSAID/imgs}"
GT_DIR="${GT_DIR:-/path/to/iSAID/D2masks}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/visualization/iSAID}"

# Process the first N images in filename order; 0 processes all images.
NUM_SAMPLES="${NUM_SAMPLES:-0}"
# Set to 0 to skip GT visualization. Masks must be named <image-stem>.png.
SAVE_GT="${SAVE_GT:-1}"

case "$NUM_SAMPLES" in
    ''|*[!0-9]*) echo "NUM_SAMPLES must be a non-negative integer." >&2; exit 1 ;;
esac
case "$SAVE_GT" in
    0|1) ;;
    *) echo "SAVE_GT must be 0 or 1." >&2; exit 1 ;;
esac

for required_file in "$CONFIG" "$WEIGHTS" "$RSIB_CKPT" "$CLASS_JSON"; do
    if [ ! -f "$required_file" ]; then
        echo "Required file not found: $required_file" >&2
        exit 1
    fi
done
if [ ! -d "$IMAGE_DIR" ]; then
    echo "Image directory not found: $IMAGE_DIR" >&2
    exit 1
fi

# Collect images once so predictions and GT use the same selection.
set --
for image in "$IMAGE_DIR"/*; do
    [ -f "$image" ] || continue
    case "$image" in
        *.[jJ][pP][gG]|*.[jJ][pP][eE][gG]|*.[pP][nN][gG]|*.[tT][iI][fF]|*.[tT][iI][fF][fF])
            set -- "$@" "$image"
            ;;
        *) continue ;;
    esac
    if [ "$NUM_SAMPLES" -gt 0 ] && [ "$#" -ge "$NUM_SAMPLES" ]; then
        break
    fi
done
if [ "$#" -eq 0 ]; then
    echo "No supported images found in: $IMAGE_DIR" >&2
    exit 1
fi

if [ "$SAVE_GT" = 1 ]; then
    for image do
        image_name="${image##*/}"
        mask="$GT_DIR/${image_name%.*}.png"
        if [ ! -f "$mask" ]; then
            echo "Paired GT mask not found: $mask" >&2
            exit 1
        fi
    done
fi

# Render predictions with the existing evaluation settings.
mkdir -p "$OUTPUT_DIR/Ours"
python demo/demo.py \
    --config-file "$CONFIG" \
    --input "$@" \
    --output "$OUTPUT_DIR/Ours" \
    --opts \
    MODEL.WEIGHTS "$WEIGHTS" \
    MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON "$CLASS_JSON" \
    DATASETS.TEST "('$DATASET_NAME',)" \
    TEST.SLIDING_WINDOW "False" \
    MODEL.SEM_SEG_HEAD.POOLING_SIZES "[1,1]"

# Render paired GT masks using the same dataset metadata.
if [ "$SAVE_GT" = 1 ]; then
    mkdir -p "$OUTPUT_DIR/GT"
    python demo/demo_visual_gt.py \
        --config-file "$CONFIG" \
        --input "$@" \
        --gt "$GT_DIR" \
        --output "$OUTPUT_DIR/GT" \
        --opts \
        MODEL.WEIGHTS "$WEIGHTS" \
        MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON "$CLASS_JSON" \
        DATASETS.TEST "('$DATASET_NAME',)" \
        TEST.SLIDING_WINDOW "False" \
        MODEL.SEM_SEG_HEAD.POOLING_SIZES "[1,1]"
fi
