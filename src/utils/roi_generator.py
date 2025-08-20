"""
ROI 마스크 생성 유틸리티
철로 영역을 사다리꼴 형태로 정의하여 ROI 마스크를 생성합니다.
"""

import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def apply_roi_mask_by_params(
    mask: np.ndarray,
    bottom_x1_ratio: float = 0.3,
    bottom_x2_ratio: float = 0.65,
    top_x1_ratio: float = 0.45,
    top_x2_ratio: float = 0.55,
    top_y_ratio: float = 0.6
) -> Tuple[np.ndarray, np.ndarray]:
    """
    사다리꼴 형태의 ROI를 파라미터로 지정해서 생성
    
    Args:
        mask: 입력 마스크 (H, W)
        bottom_x1_ratio: 하단 좌측 x좌표 비율 (0~1)
        bottom_x2_ratio: 하단 우측 x좌표 비율 (0~1)
        top_x1_ratio: 상단 좌측 x좌표 비율 (0~1)
        top_x2_ratio: 상단 우측 x좌표 비율 (0~1)
        top_y_ratio: 상단 y 좌표 위치 비율 (0~1, 위쪽 비율)
    
    Returns:
        (적용된 ROI 마스크, 꼭짓점 좌표 pts)
    """
    h, w = mask.shape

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
        [x1_top, top_y]
    ], dtype=np.int32)

    # ROI 마스크 만들기
    roi_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.fillPoly(roi_mask, [pts], 1)

    # ROI 적용
    masked = mask * roi_mask

    return masked, pts


def create_railway_roi_mask(
    width: int,
    height: int,
    bottom_x1_ratio: float = 0.3,
    bottom_x2_ratio: float = 0.65,
    top_x1_ratio: float = 0.45,
    top_x2_ratio: float = 0.55,
    top_y_ratio: float = 0.6
) -> np.ndarray:
    """
    철로 형태의 사다리꼴 ROI 마스크를 생성합니다.
    
    Args:
        width: 이미지 가로 크기
        height: 이미지 세로 크기
        bottom_x1_ratio: 하단 좌측 x좌표 비율 (0~1)
        bottom_x2_ratio: 하단 우측 x좌표 비율 (0~1)
        top_x1_ratio: 상단 좌측 x좌표 비율 (0~1)
        top_x2_ratio: 상단 우측 x좌표 비율 (0~1)
        top_y_ratio: 상단 y 좌표 위치 비율 (0~1, 위쪽 비율)
    
    Returns:
        ROI 마스크 (255=철로 영역, 0=배경)
    """
    # 기본 마스크 생성 (모든 픽셀이 1)
    base_mask = np.ones((height, width), dtype=np.uint8)
    
    # 사다리꼴 ROI 적용
    roi_mask, pts = apply_roi_mask_by_params(
        base_mask,
        bottom_x1_ratio=bottom_x1_ratio,
        bottom_x2_ratio=bottom_x2_ratio,
        top_x1_ratio=top_x1_ratio,
        top_x2_ratio=top_x2_ratio,
        top_y_ratio=top_y_ratio
    )
    
    # 0/1 -> 0/255로 변환
    roi_mask = roi_mask * 255
    
    logger.debug(f"Created railway ROI mask: {width}x{height}, vertices: {pts}")
    
    return roi_mask


def create_roi_masks_for_images(
    image_paths: list,
    output_dir: str,
    roi_params: Optional[dict] = None,
    save_visualization: bool = False
) -> None:
    """
    여러 이미지에 대해 ROI 마스크를 일괄 생성합니다.
    
    Args:
        image_paths: 이미지 파일 경로 리스트
        output_dir: ROI 마스크 출력 디렉토리
        roi_params: ROI 파라미터 딕셔너리 (None이면 기본값 사용)
        save_visualization: 시각화 이미지도 저장할지 여부
    """
    import os
    from pathlib import Path
    
    if roi_params is None:
        roi_params = {}
    
    os.makedirs(output_dir, exist_ok=True)
    
    if save_visualization:
        vis_dir = os.path.join(output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
    
    for image_path in image_paths:
        try:
            # 이미지 로드
            image = Image.open(image_path)
            width, height = image.size
            
            # ROI 마스크 생성
            roi_mask = create_railway_roi_mask(width, height, **roi_params)
            
            # 마스크 저장
            base_name = Path(image_path).stem
            mask_path = os.path.join(output_dir, f"{base_name}.png")
            
            mask_image = Image.fromarray(roi_mask, mode='L')
            mask_image.save(mask_path)
            
            # 시각화 저장 (옵션)
            if save_visualization:
                vis_image = visualize_roi_on_image(image, roi_mask)
                vis_path = os.path.join(vis_dir, f"{base_name}_roi.jpg")
                vis_image.save(vis_path, quality=95)
            
            logger.debug(f"Created ROI mask for {base_name}: {mask_path}")
            
        except Exception as e:
            logger.error(f"Failed to create ROI mask for {image_path}: {e}")


def visualize_roi_on_image(
    image: Image.Image,
    roi_mask: np.ndarray,
    overlay_alpha: float = 0.3,
    roi_color: Tuple[int, int, int] = (0, 255, 0)
) -> Image.Image:
    """
    이미지 위에 ROI 영역을 시각화합니다.
    
    Args:
        image: 원본 이미지 (PIL Image)
        roi_mask: ROI 마스크 (0/255)
        overlay_alpha: 오버레이 투명도
        roi_color: ROI 영역 색상 (R, G, B)
    
    Returns:
        ROI가 오버레이된 이미지
    """
    # PIL 이미지를 numpy 배열로 변환
    img_array = np.array(image.convert('RGB'))
    
    # ROI 마스크를 3채널로 확장
    roi_mask_norm = roi_mask / 255.0
    roi_overlay = np.zeros_like(img_array)
    roi_overlay[:, :, 0] = roi_color[0] * roi_mask_norm
    roi_overlay[:, :, 1] = roi_color[1] * roi_mask_norm
    roi_overlay[:, :, 2] = roi_color[2] * roi_mask_norm
    
    # 오버레이 적용
    result = img_array * (1 - overlay_alpha * roi_mask_norm[:, :, np.newaxis]) + \
             roi_overlay * overlay_alpha
    
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    return Image.fromarray(result)


def get_roi_statistics(roi_mask: np.ndarray) -> dict:
    """
    ROI 마스크의 통계 정보를 계산합니다.
    
    Args:
        roi_mask: ROI 마스크 (0/255)
    
    Returns:
        통계 정보 딕셔너리
    """
    total_pixels = roi_mask.shape[0] * roi_mask.shape[1]
    roi_pixels = np.sum(roi_mask > 127)
    roi_ratio = roi_pixels / total_pixels
    
    # ROI 영역의 바운딩 박스 계산
    roi_coords = np.where(roi_mask > 127)
    if len(roi_coords[0]) > 0:
        min_y, max_y = np.min(roi_coords[0]), np.max(roi_coords[0])
        min_x, max_x = np.min(roi_coords[1]), np.max(roi_coords[1])
        bbox_width = max_x - min_x + 1
        bbox_height = max_y - min_y + 1
    else:
        min_x = min_y = max_x = max_y = 0
        bbox_width = bbox_height = 0
    
    return {
        'total_pixels': total_pixels,
        'roi_pixels': roi_pixels,
        'roi_ratio': roi_ratio,
        'bbox': {
            'min_x': min_x,
            'min_y': min_y,
            'max_x': max_x,
            'max_y': max_y,
            'width': bbox_width,
            'height': bbox_height
        }
    }


# 일반적인 철로 ROI 프리셋들
RAILWAY_ROI_PRESETS = {
    'default': {
        'bottom_x1_ratio': 0.3,
        'bottom_x2_ratio': 0.65,
        'top_x1_ratio': 0.45,
        'top_x2_ratio': 0.55,
        'top_y_ratio': 0.6
    },
    'narrow': {
        'bottom_x1_ratio': 0.35,
        'bottom_x2_ratio': 0.6,
        'top_x1_ratio': 0.46,
        'top_x2_ratio': 0.54,
        'top_y_ratio': 0.5
    },
    'wide': {
        'bottom_x1_ratio': 0.25,
        'bottom_x2_ratio': 0.7,
        'top_x1_ratio': 0.42,
        'top_x2_ratio': 0.58,
        'top_y_ratio': 0.65
    },
    'distant': {
        'bottom_x1_ratio': 0.3,
        'bottom_x2_ratio': 0.65,
        'top_x1_ratio': 0.47,
        'top_x2_ratio': 0.53,
        'top_y_ratio': 0.4
    }
}


def create_roi_mask_from_preset(
    width: int,
    height: int,
    preset_name: str = 'default'
) -> np.ndarray:
    """
    프리셋을 사용하여 ROI 마스크를 생성합니다.
    
    Args:
        width: 이미지 가로 크기
        height: 이미지 세로 크기
        preset_name: 프리셋 이름 ('default', 'narrow', 'wide', 'distant')
    
    Returns:
        ROI 마스크
    """
    if preset_name not in RAILWAY_ROI_PRESETS:
        logger.warning(f"Unknown preset '{preset_name}', using 'default'")
        preset_name = 'default'
    
    params = RAILWAY_ROI_PRESETS[preset_name]
    return create_railway_roi_mask(width, height, **params)