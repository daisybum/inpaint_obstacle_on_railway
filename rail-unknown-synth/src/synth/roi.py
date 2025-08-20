from __future__ import annotations
import random
from typing import List, Tuple
import numpy as np
import cv2
from PIL import Image, ImageDraw

Point = Tuple[int, int]
Circle = Tuple[int, int, int]  # (cx, cy, r)


def apply_roi_mask_by_params(
	mask,
	bottom_x1_ratio: float = 0.3,
	bottom_x2_ratio: float = 0.65,
	top_x1_ratio: float = 0.45,
	top_x2_ratio: float = 0.55,
	top_y_ratio: float = 0.6,
):
	"""
	사다리꼴 형태의 ROI를 파라미터로 지정해서 생성.

	- bottom_x1_ratio, bottom_x2_ratio: 하단 좌우 x좌표 (0~1 비율)
	- top_x1_ratio, top_x2_ratio: 상단 좌우 x좌표 (0~1 비율)
	- top_y_ratio: 상단 y 좌표 위치 (0~1, 위쪽 비율)

	반환: (적용된 ROI 마스크(np.uint8, 0/255), 꼭짓점 좌표 pts[np.int32, (4,2)])
	"""
	# 입력 mask는 크기 정보를 위해 사용. 내용은 무시하고 새 ROI 마스크를 생성한다.
	if isinstance(mask, Image.Image):
		w, h = mask.size
	else:
		h, w = mask.shape[:2]

	# 비율 값 클램프
	def _clamp01(v: float) -> float:
		return max(0.0, min(1.0, float(v)))

	bottom_x1_ratio = _clamp01(bottom_x1_ratio)
	bottom_x2_ratio = _clamp01(bottom_x2_ratio)
	top_x1_ratio = _clamp01(top_x1_ratio)
	top_x2_ratio = _clamp01(top_x2_ratio)
	top_y_ratio = _clamp01(top_y_ratio)

	# 꼭짓점 좌표 계산
	x1_bot = int(w * bottom_x1_ratio)
	x2_bot = int(w * bottom_x2_ratio)
	x1_top = int(w * top_x1_ratio)
	x2_top = int(w * top_x2_ratio)
	top_y = int(h * top_y_ratio)
	bottom_y = h - 1

	# 사다리꼴 꼭짓점 정의 (하단 왼→오, 상단 오→왼)
	pts = np.array([
		[x1_bot, bottom_y],
		[x2_bot, bottom_y],
		[x2_top, top_y],
		[x1_top, top_y],
	], dtype=np.int32)

	roi_mask = np.zeros((h, w), dtype=np.uint8)
	cv2.fillPoly(roi_mask, [pts], 255)
	return roi_mask, pts


def ensure_size_match(roi_mask: Image.Image, width: int, height: int) -> Image.Image:
	if roi_mask.size != (width, height):
		return roi_mask.resize((width, height), resample=Image.NEAREST)
	return roi_mask


def eroded_center_candidates(roi_mask_array: np.ndarray, radius_px: int) -> np.ndarray:
	# roi_mask_array: HxW uint8, 255 inside ROI
	r = max(1, int(radius_px))
	kernel_size = 2 * r + 1
	kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
	eroded = cv2.erode(roi_mask_array, kernel)
	return np.column_stack(np.where(eroded == 255))  # (N, 2) -> (y, x)


def sample_circles_in_roi(
	width: int,
	height: int,
	roi_mask: Image.Image,
	n_circles: int,
	min_ratio: float,
	max_ratio: float,
	rng: random.Random,
	max_attempts_per_circle: int = 50,
) -> List[Circle]:
	roi_mask = ensure_size_match(roi_mask, width, height).convert("L")
	roi_np = np.array(roi_mask, dtype=np.uint8)
	circles: List[Circle] = []

	for _ in range(n_circles):
		ok = False
		for _ in range(max_attempts_per_circle):
			diameter_ratio = rng.uniform(min_ratio, max_ratio)
			radius = max(2, int(0.5 * diameter_ratio * width))

			cands = eroded_center_candidates(roi_np, radius)
			if cands.size == 0:
				continue
			# reject centers too close to existing circles to reduce heavy overlap
			rng.shuffle(cands.tolist())
			for (cy, cx) in cands:
				if all((cx - ex) ** 2 + (cy - ey) ** 2 >= (radius + er + 4) ** 2 for (ex, ey, er) in circles):
					circles.append((int(cx), int(cy), int(radius)))
					ok = True
					break
			if ok:
				break
		# if not ok, skip adding this circle
	return circles


def render_circle_mask(width: int, height: int, circles: List[Circle]) -> Image.Image:
	mask = Image.new("L", (width, height), 0)
	draw = ImageDraw.Draw(mask)
	for (cx, cy, r) in circles:
		draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
	return mask


def yolo_boxes_from_circles(width: int, height: int, circles: List[Circle], diameter_scale: float = 0.8) -> List[Tuple[float, float, float, float]]:
	boxes = []
	# 원 지름 대비 YOLO 박스 크기 비율(기본 0.8)
	s = max(0.0, float(diameter_scale))
	for (cx, cy, r) in circles:
		d_scaled = (2.0 * r) * s
		w = d_scaled
		h = d_scaled
		xc = cx / width
		yc = cy / height
		bw = w / width
		bh = h / height
		boxes.append((xc, yc, bw, bh))
	return boxes
