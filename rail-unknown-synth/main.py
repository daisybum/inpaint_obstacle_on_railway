#!/usr/bin/env python3
"""
rail-unknown-synth main entry

YOLO 학습용 합성 데이터 생성 (인페인트) 실행 파일.
`src.synth.pipeline`의 CLI를 그대로 위임합니다.
사용 예:

    python main.py \
      --background_dir data/backgrounds \
      --roi_mask_dir data/roi_masks \
      --output_root data/yolo \
      --train_val_split 0.9 \
      --max_images 0 \
      --steps 30 \
      --guidance 30 \
      --seed 42
"""

from __future__ import annotations

import sys


def main() -> None:
    # `src.synth.pipeline` 내부에서 argparse로 직접 인자를 파싱하고 실행합니다.
    from src.synth.pipeline import main as synth_main

    synth_main()


if __name__ == "__main__":
    sys.exit(main())

