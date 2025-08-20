#!/bin/bash

# YOLO Training Script for Unknown Object Detection

set -e

# Default values
DATA_YAML="data.yaml"
MODEL="yolo11s.pt"
IMGSZ=1280
EPOCHS=100
BATCH=16
DEVICE=""
PROJECT="runs/detect"
NAME="unknown_objects"
WORKERS=8
PATIENCE=50
SAVE_PERIOD=10

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --data)
            DATA_YAML="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --imgsz)
            IMGSZ="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch)
            BATCH="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --project)
            PROJECT="$2"
            shift 2
            ;;
        --name)
            NAME="$2"
            shift 2
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --patience)
            PATIENCE="$2"
            shift 2
            ;;
        --save_period)
            SAVE_PERIOD="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --data FILE             Data YAML file (default: data.yaml)"
            echo "  --model MODEL           Model to use (default: yolo11s.pt)"
            echo "  --imgsz SIZE            Image size (default: 1280)"
            echo "  --epochs N              Number of epochs (default: 100)"
            echo "  --batch N               Batch size (default: 16)"
            echo "  --device DEVICE         Device to use (auto-detect if not specified)"
            echo "  --project DIR           Project directory (default: runs/detect)"
            echo "  --name NAME             Experiment name (default: unknown_objects)"
            echo "  --workers N             Number of workers (default: 8)"
            echo "  --patience N            Early stopping patience (default: 50)"
            echo "  --save_period N         Model save period (default: 10)"
            echo "  -h, --help              Show this help message"
            echo ""
            echo "Available models:"
            echo "  yolo11n.pt    - Nano (fastest, least accurate)"
            echo "  yolo11s.pt    - Small (good balance)"
            echo "  yolo11m.pt    - Medium (better accuracy)"
            echo "  yolo11l.pt    - Large (high accuracy)"
            echo "  yolo11x.pt    - Extra Large (best accuracy, slowest)"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Check if virtual environment is activated
if [[ -z "$VIRTUAL_ENV" ]]; then
    echo "Warning: Virtual environment not detected. Activating .venv..."
    if [[ -f ".venv/bin/activate" ]]; then
        source .venv/bin/activate
    else
        echo "Error: Virtual environment not found. Please run scripts/setup.sh first."
        exit 1
    fi
fi

# Check if data file exists
if [[ ! -f "$DATA_YAML" ]]; then
    echo "Error: Data YAML file not found: $DATA_YAML"
    echo "Please run dataset generation first: ./scripts/gen_dataset.sh"
    exit 1
fi

# Check if dataset exists
DATASET_PATH=$(python -c "import yaml; print(yaml.safe_load(open('$DATA_YAML'))['path'])")
if [[ ! -d "$DATASET_PATH" ]]; then
    echo "Error: Dataset directory not found: $DATASET_PATH"
    echo "Please run dataset generation first: ./scripts/gen_dataset.sh"
    exit 1
fi

# Auto-detect device if not specified
if [[ -z "$DEVICE" ]]; then
    if python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        DEVICE="0"  # Use first GPU
        echo "Auto-detected CUDA device: GPU 0"
    else
        DEVICE="cpu"
        echo "Auto-detected device: CPU"
        echo "Warning: Training on CPU will be very slow. Consider using a GPU."
    fi
fi

echo "=== YOLO Training Configuration ==="
echo "Data file: $DATA_YAML"
echo "Model: $MODEL"
echo "Image size: $IMGSZ"
echo "Epochs: $EPOCHS"
echo "Batch size: $BATCH"
echo "Device: $DEVICE"
echo "Project: $PROJECT"
echo "Name: $NAME"
echo "Workers: $WORKERS"
echo "Patience: $PATIENCE"
echo "Save period: $SAVE_PERIOD"
echo ""

# Check dataset statistics
echo "=== Dataset Statistics ==="
python -c "
import yaml
import os
from pathlib import Path

data = yaml.safe_load(open('$DATA_YAML'))
train_dir = Path(data['path']) / data['train']
val_dir = Path(data['path']) / data['val']

train_images = list(train_dir.glob('*.jpg')) + list(train_dir.glob('*.png'))
val_images = list(val_dir.glob('*.jpg')) + list(val_dir.glob('*.png'))

print(f'Train images: {len(train_images)}')
print(f'Validation images: {len(val_images)}')
print(f'Total images: {len(train_images) + len(val_images)}')
print(f'Classes: {data[\"names\"]}')
"
echo ""

# Start training
echo "Starting YOLO training..."
echo "Command: yolo detect train data=$DATA_YAML model=$MODEL imgsz=$IMGSZ epochs=$EPOCHS batch=$BATCH device=$DEVICE project=$PROJECT name=$NAME workers=$WORKERS patience=$PATIENCE save_period=$SAVE_PERIOD"
echo ""

yolo detect train \
    data="$DATA_YAML" \
    model="$MODEL" \
    imgsz="$IMGSZ" \
    epochs="$EPOCHS" \
    batch="$BATCH" \
    device="$DEVICE" \
    project="$PROJECT" \
    name="$NAME" \
    workers="$WORKERS" \
    patience="$PATIENCE" \
    save_period="$SAVE_PERIOD" \
    verbose=True

echo ""
echo "=== Training Complete ==="
echo "Results saved to: $PROJECT/$NAME"
echo ""
echo "To validate the model, run:"
echo "  yolo detect val model=$PROJECT/$NAME/weights/best.pt data=$DATA_YAML"
echo ""
echo "To run inference, run:"
echo "  yolo detect predict model=$PROJECT/$NAME/weights/best.pt source=path/to/images"