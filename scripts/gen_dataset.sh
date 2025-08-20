#!/bin/bash

# YOLO Unknown Synth Dataset Generation Script

set -e

# Default values
CONFIG_FILE="configs/synth.yaml"
BACKGROUND_DIR="data/backgrounds"
ROI_MASK_DIR="data/roi_masks"
OUTPUT_ROOT="data/yolo"
TRAIN_VAL_SPLIT=0.9
MAX_IMAGES=""
LOG_LEVEL="INFO"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --background_dir)
            BACKGROUND_DIR="$2"
            shift 2
            ;;
        --roi_mask_dir)
            ROI_MASK_DIR="$2"
            shift 2
            ;;
        --output_root)
            OUTPUT_ROOT="$2"
            shift 2
            ;;
        --train_val_split)
            TRAIN_VAL_SPLIT="$2"
            shift 2
            ;;
        --max_images)
            MAX_IMAGES="$2"
            shift 2
            ;;
        --log_level)
            LOG_LEVEL="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --config FILE           Configuration YAML file (default: configs/synth.yaml)"
            echo "  --background_dir DIR    Background images directory (default: data/backgrounds)"
            echo "  --roi_mask_dir DIR      ROI masks directory (default: data/roi_masks)"
            echo "  --output_root DIR       Output root directory (default: data/yolo)"
            echo "  --train_val_split RATIO Train/validation split ratio (default: 0.9)"
            echo "  --max_images N          Maximum number of images to process"
            echo "  --log_level LEVEL       Logging level (default: INFO)"
            echo "  -h, --help              Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done
# Check required directories
if [[ ! -d "$BACKGROUND_DIR" ]]; then
    echo "Error: Background directory not found: $BACKGROUND_DIR"
    echo "Please place your railway background images in this directory."
    exit 1
fi

if [[ ! -d "$ROI_MASK_DIR" ]]; then
    echo "Error: ROI mask directory not found: $ROI_MASK_DIR"
    echo "Please place your ROI mask images in this directory."
    exit 1
fi

if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "Error: Configuration file not found: $CONFIG_FILE"
    exit 1
fi

if [[ ! -f "data/prompts.txt" ]]; then
    echo "Error: Prompts file not found: data/prompts.txt"
    echo "Please create this file with your object prompts (one per line)."
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_ROOT"

echo "=== YOLO Unknown Synth Dataset Generation ==="
echo "Configuration: $CONFIG_FILE"
echo "Background images: $BACKGROUND_DIR"
echo "ROI masks: $ROI_MASK_DIR"
echo "Output directory: $OUTPUT_ROOT"
echo "Train/val split: $TRAIN_VAL_SPLIT"
if [[ -n "$MAX_IMAGES" ]]; then
    echo "Max images: $MAX_IMAGES"
fi
echo "Log level: $LOG_LEVEL"
echo ""

# Build command
CMD="python -m src.synth.pipeline"
CMD="$CMD --config $CONFIG_FILE"
CMD="$CMD --background_dir $BACKGROUND_DIR"
CMD="$CMD --roi_mask_dir $ROI_MASK_DIR"
CMD="$CMD --output_root $OUTPUT_ROOT"
CMD="$CMD --train_val_split $TRAIN_VAL_SPLIT"
CMD="$CMD --log_level $LOG_LEVEL"

if [[ -n "$MAX_IMAGES" ]]; then
    CMD="$CMD --max_images $MAX_IMAGES"
fi

echo "Running: $CMD"
echo ""

# Execute
eval $CMD

echo ""
echo "=== Generation Complete ==="
echo "Results saved to: $OUTPUT_ROOT"
echo "YOLO configuration: data.yaml"
echo ""
echo "To train YOLO model, run:"
echo "  ./scripts/train_yolo.sh"