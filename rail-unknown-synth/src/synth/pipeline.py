from __future__ import annotations
import argparse
import os
from pathlib import Path
import random
from typing import List

from PIL import Image
import numpy as np
from tqdm import tqdm
import yaml

from .roi import sample_circles_in_roi, render_circle_mask, yolo_boxes_from_circles, apply_roi_mask_by_params
from .prompts import load_prompts, PromptCycler
from .inpaint import FluxFillWrapper


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser()
	p.add_argument("--config", type=str, default="", help="YAML 설정 파일 경로")
	p.add_argument("--model", type=str, default="black-forest-labs/FLUX.1-Fill-dev", help="Hugging Face 모델 ID (예: diffusionbee/fooocus_inpainting)")
	p.add_argument("--background_dir", type=str, required=True)
	p.add_argument("--roi_mask_dir", type=str, required=False, default="", help="ROI 마스크 폴더(선택). 비어있거나 파일이 없으면 자동 ROI 생성")
	p.add_argument("--output_root", type=str, required=True)
	p.add_argument("--train_val_split", type=float, default=0.9)
	p.add_argument("--max_images", type=int, default=0, help="0=무제한")
	p.add_argument("--log_level", type=str, default="INFO")
	p.add_argument("--steps", type=int, default=50)
	p.add_argument("--guidance", type=float, default=30.0)
	p.add_argument("--seed", type=int, default=42)
	p.add_argument("--min_circle_ratio", type=float, default=1.0/25.0)
	p.add_argument("--max_circle_ratio", type=float, default=1.0/10.0)
	p.add_argument("--prompts_file", type=str, default="rail-unknown-synth/data/prompts.txt")
	# 정밀도 선택: 기본 자동, 필요 시 fp16/bf16 강제 지정
	p.add_argument("--dtype", type=str, choices=["fp32", "fp16", "bf16"], default="", help="모델 가중치/연산 정밀도 (기본: 자동)")
	# ROI 자동 생성 파라미터
	p.add_argument("--roi_auto_if_missing", action="store_true", help="roi 마스크 파일이 없을 경우 자동 생성 사용")
	p.add_argument("--roi_bottom_x1_ratio", type=float, default=0.3)
	p.add_argument("--roi_bottom_x2_ratio", type=float, default=0.65)
	p.add_argument("--roi_top_x1_ratio", type=float, default=0.45)
	p.add_argument("--roi_top_x2_ratio", type=float, default=0.55)
	p.add_argument("--roi_top_y_ratio", type=float, default=0.6)
	return p.parse_args()


def ensure_dirs(root: Path) -> None:
	for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
		(root / sub).mkdir(parents=True, exist_ok=True)


def write_data_yaml(root: Path) -> None:
	data_yaml = f"""path: {root}
train: images/train
val: images/val
nc: 1
names: [unknown]
"""
	(root / "data.yaml").write_text(data_yaml, encoding="utf-8")


def save_yolo_label(label_path: Path, boxes: List[tuple]) -> None:
	lines = [f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for (xc, yc, w, h) in boxes]
	label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def assign_split(rng: random.Random, split_ratio: float) -> str:
	return "train" if rng.random() < split_ratio else "val"


def main() -> None:
	args = parse_args()
	rng = random.Random(args.seed)

	# 설정 파일 로드 및 HF 토큰 주입
	config = {}
	if args.config:
		try:
			with open(args.config, "r", encoding="utf-8") as f:
				config = yaml.safe_load(f) or {}
		except Exception as e:
			print(f"[WARN] 설정 파일 로드 실패: {e}")

	# 환경변수에 HF_TOKEN이 없고, 설정 파일에 hf_token이 있으면 주입
	hf_token = config.get("hf_token") if isinstance(config, dict) else None
	if hf_token and not os.environ.get("HF_TOKEN"):
		os.environ["HF_TOKEN"] = str(hf_token)

	bg_dir = Path(args.background_dir)
	roi_dir = Path(args.roi_mask_dir) if args.roi_mask_dir else None
	out_root = Path(args.output_root)
	ensure_dirs(out_root)
	write_data_yaml(out_root)

	prompts = load_prompts(args.prompts_file)
	cycler = PromptCycler(prompts)
	inpaint = FluxFillWrapper(steps=args.steps, guidance=args.guidance, dtype_override=(args.dtype or None), model_id=args.model)

	bg_paths = sorted([p for p in bg_dir.glob("**/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
	if args.max_images > 0:
		bg_paths = bg_paths[: args.max_images]

	pbar = tqdm(bg_paths, desc="Synth")
	for bg_path in pbar:
		roi_path = (roi_dir / (bg_path.stem + ".png")) if roi_dir else None
		image = Image.open(bg_path).convert("RGB")
		w, h = image.size

		# ROI 마스크 확보: 파일 우선, 없으면 옵션에 따라 자동 생성
		roi = None
		if roi_path and roi_path.exists():
			roi = Image.open(roi_path).convert("L")
		elif args.roi_auto_if_missing or not roi_path:
			blank = np.zeros((h, w), dtype=np.uint8)
			roi_np, _ = apply_roi_mask_by_params(
				blank,
				bottom_x1_ratio=args.roi_bottom_x1_ratio,
				bottom_x2_ratio=args.roi_bottom_x2_ratio,
				top_x1_ratio=args.roi_top_x1_ratio,
				top_x2_ratio=args.roi_top_x2_ratio,
				top_y_ratio=args.roi_top_y_ratio,
			)
			roi = Image.fromarray(roi_np, mode="L")
		else:
			# ROI가 없고 자동 생성도 비활성인 경우 스킵
			continue

		n_circles = 1 if rng.random() < 0.5 else 2
		circles = sample_circles_in_roi(
			width=w,
			height=h,
			roi_mask=roi,
			n_circles=n_circles,
			min_ratio=args.min_circle_ratio,
			max_ratio=args.max_circle_ratio,
			rng=rng,
		)
		if not circles:
			continue

		mask = render_circle_mask(w, h, circles)
		boxes = yolo_boxes_from_circles(w, h, circles, diameter_scale=0.8)

		prompts_sel = cycler.next(k=len(circles))
		prompt = " and ".join(prompts_sel)

		pbar.write(f"[PROMPT] {bg_path.name}: {prompt}")

		try:
			out_img = inpaint.inpaint(image, mask, prompt, seed=rng.randint(0, 1_000_000_000))
		except Exception as e:
			print(f"inpaint failed for {bg_path.name}: {e}")
			continue

		split = assign_split(rng, args.train_val_split)
		img_out_path = out_root / "images" / split / f"{bg_path.stem}.jpg"
		label_out_path = out_root / "labels" / split / f"{bg_path.stem}.txt"
		out_img.save(img_out_path, quality=95)
		save_yolo_label(label_out_path, boxes)

	pbar.close()
	print("Done. Output root:", out_root)


if __name__ == "__main__":
	main()
