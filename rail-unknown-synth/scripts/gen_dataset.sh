#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE="configs/synth.yaml"
BACKGROUND_DIR="data/backgrounds"
ROI_MASK_DIR="data/roi_masks"
OUTPUT_ROOT="data/yolo"
TRAIN_VAL_SPLIT=0.9
MAX_IMAGES=0
LOG_LEVEL="INFO"
STEPS=30
GUIDANCE=30
SEED=42

while [[ $# -gt 0 ]]; do
	case $1 in
		--config) CONFIG_FILE="$2"; shift 2;;
		--background_dir) BACKGROUND_DIR="$2"; shift 2;;
		--roi_mask_dir) ROI_MASK_DIR="$2"; shift 2;;
		--output_root) OUTPUT_ROOT="$2"; shift 2;;
		--train_val_split) TRAIN_VAL_SPLIT="$2"; shift 2;;
		--max_images) MAX_IMAGES="$2"; shift 2;;
		--log_level) LOG_LEVEL="$2"; shift 2;;
		--steps) STEPS="$2"; shift 2;;
		--guidance) GUIDANCE="$2"; shift 2;;
		--seed) SEED="$2"; shift 2;;
		-h|--help)
			echo "Usage: $0 [OPTIONS]"; echo "";
			echo "  --background_dir DIR     배경 이미지 디렉터리 (default: data/backgrounds)";
			echo "  --roi_mask_dir DIR       ROI 마스크 디렉터리 (default: data/roi_masks)";
			echo "  --output_root DIR        출력 루트 (default: data/yolo)";
			echo "  --train_val_split RATIO  train/val 비율 (default: 0.9)";
			echo "  --max_images N           최대 처리 이미지 수(0=무제한)";
			echo "  --steps N                확산 스텝 (default: 30)";
			echo "  --guidance G             guidance scale (default: 30)";
			echo "  --seed S                 시드 (default: 42)";
			exit 0;;
		*) echo "Unknown option: $1"; exit 1;;
	esac
done

if [[ ! -d "$BACKGROUND_DIR" ]]; then echo "Error: $BACKGROUND_DIR"; exit 1; fi
if [[ ! -d "$ROI_MASK_DIR" ]]; then echo "Error: $ROI_MASK_DIR"; exit 1; fi
if [[ ! -f "data/prompts.txt" ]]; then echo "Error: data/prompts.txt"; exit 1; fi

mkdir -p "$OUTPUT_ROOT"

echo "=== Generate Unknown Synth (FLUX Fill) ==="
echo "Background: $BACKGROUND_DIR"
echo "ROI masks:  $ROI_MASK_DIR"
echo "Output:     $OUTPUT_ROOT"
echo "Split:      $TRAIN_VAL_SPLIT"
echo "Max images: $MAX_IMAGES"
echo "Steps:      $STEPS"
echo "Guidance:   $GUIDANCE"
echo "Seed:       $SEED"

CMD="python -m src.synth.pipeline --background_dir $BACKGROUND_DIR --roi_mask_dir $ROI_MASK_DIR --output_root $OUTPUT_ROOT --train_val_split $TRAIN_VAL_SPLIT --log_level $LOG_LEVEL --steps $STEPS --guidance $GUIDANCE --seed $SEED"
if [[ "$MAX_IMAGES" != "0" ]]; then CMD+=" --max_images $MAX_IMAGES"; fi

echo "Running: $CMD"
$CMD
