"""
ROI 내부 원 배치 모듈
거리변환을 이용해 ROI 마스크 내부에 원을 안전하게 배치합니다.
"""

import numpy as np
import cv2
import random
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class CircleSampler:
    """ROI 마스크 내부에 원을 배치하는 클래스"""
    
    def __init__(self, min_distance_factor: float = 1.2):
        """
        Args:
            min_distance_factor: 원 간 최소 거리 계수 (중심간 거리 >= factor * (r1+r2))
        """
        self.min_distance_factor = min_distance_factor
    
    def sample_circles_in_roi(
        self,
        roi_mask: np.ndarray,
        image_width: int,
        image_height: int,
        n_circles: int,
        diameter_min_ratio: float = 0.04,
        diameter_max_ratio: float = 0.10,
        max_attempts: int = 100
    ) -> List[Tuple[int, int, float]]:
        """
        ROI 마스크 내부에 원을 배치합니다.
        
        Args:
            roi_mask: ROI 마스크 (255=유효 영역, 0=무효 영역)
            image_width: 이미지 가로 크기
            image_height: 이미지 세로 크기
            n_circles: 배치할 원의 개수
            diameter_min_ratio: 최소 지름 비율 (이미지 가로 대비)
            diameter_max_ratio: 최대 지름 비율 (이미지 가로 대비)
            max_attempts: 각 원당 최대 시도 횟수
            
        Returns:
            List of (center_x, center_y, radius) tuples
        """
        if roi_mask.shape[:2] != (image_height, image_width):
            raise ValueError(f"ROI mask shape {roi_mask.shape[:2]} doesn't match image size ({image_height}, {image_width})")
        
        # ROI 마스크를 이진화
        roi_binary = (roi_mask > 127).astype(np.uint8)
        
        if np.sum(roi_binary) == 0:
            logger.warning("ROI mask is empty")
            return []
        
        # 거리변환 계산
        distance_transform = cv2.distanceTransform(roi_binary, cv2.DIST_L2, 3)
        
        circles = []
        working_distance_map = distance_transform.copy()
        
        for circle_idx in range(n_circles):
            circle_placed = False
            
            for attempt in range(max_attempts):
                # 랜덤 지름 결정
                diameter = random.uniform(diameter_min_ratio, diameter_max_ratio) * image_width
                radius = diameter / 2.0
                
                # 현재 거리변환에서 반지름 이상의 여유가 있는 픽셀 찾기
                valid_mask = working_distance_map >= radius
                valid_coords = np.where(valid_mask)
                
                if len(valid_coords[0]) == 0:
                    logger.debug(f"No valid positions for circle {circle_idx+1} with radius {radius:.1f} (attempt {attempt+1})")
                    continue
                
                # 랜덤하게 중심점 선택
                idx = random.randrange(len(valid_coords[0]))
                center_y = int(valid_coords[0][idx])
                center_x = int(valid_coords[1][idx])
                
                # 이미지 경계 확인
                if (center_x - radius < 0 or center_x + radius >= image_width or
                    center_y - radius < 0 or center_y + radius >= image_height):
                    continue
                
                # 다른 원들과의 거리 확인
                valid_placement = True
                for prev_cx, prev_cy, prev_r in circles:
                    distance = np.sqrt((center_x - prev_cx)**2 + (center_y - prev_cy)**2)
                    min_distance = self.min_distance_factor * (radius + prev_r)
                    
                    if distance < min_distance:
                        valid_placement = False
                        break
                
                if valid_placement:
                    circles.append((center_x, center_y, radius))
                    circle_placed = True
                    
                    # 배치된 원 주변 영역을 거리변환에서 제거
                    exclusion_radius = int(self.min_distance_factor * radius)
                    cv2.circle(working_distance_map, (center_x, center_y), exclusion_radius, 0, -1)
                    
                    logger.debug(f"Circle {circle_idx+1} placed at ({center_x}, {center_y}) with radius {radius:.1f}")
                    break
            
            if not circle_placed:
                logger.warning(f"Failed to place circle {circle_idx+1} after {max_attempts} attempts")
                break
        
        logger.info(f"Successfully placed {len(circles)} out of {n_circles} requested circles")
        return circles
    
    def create_circle_mask(
        self,
        image_width: int,
        image_height: int,
        circles: List[Tuple[int, int, float]]
    ) -> np.ndarray:
        """
        원들로부터 인페인트용 마스크를 생성합니다.
        
        Args:
            image_width: 이미지 가로 크기
            image_height: 이미지 세로 크기
            circles: (center_x, center_y, radius) 리스트
            
        Returns:
            마스크 배열 (255=인페인트 영역, 0=보존 영역)
        """
        mask = np.zeros((image_height, image_width), dtype=np.uint8)
        
        for center_x, center_y, radius in circles:
            cv2.circle(mask, (int(center_x), int(center_y)), int(radius), 255, -1)
        
        return mask
    
    def validate_circles(
        self,
        circles: List[Tuple[int, int, float]],
        roi_mask: np.ndarray,
        image_width: int,
        image_height: int
    ) -> bool:
        """
        배치된 원들이 유효한지 검증합니다.
        
        Args:
            circles: 검증할 원들
            roi_mask: ROI 마스크
            image_width: 이미지 가로 크기
            image_height: 이미지 세로 크기
            
        Returns:
            모든 원이 유효하면 True
        """
        for center_x, center_y, radius in circles:
            # 이미지 경계 확인
            if (center_x - radius < 0 or center_x + radius >= image_width or
                center_y - radius < 0 or center_y + radius >= image_height):
                logger.error(f"Circle at ({center_x}, {center_y}) with radius {radius} is outside image bounds")
                return False
            
            # ROI 내부 확인 (원의 중심이 ROI 내부에 있는지)
            if roi_mask[int(center_y), int(center_x)] < 127:
                logger.error(f"Circle center at ({center_x}, {center_y}) is outside ROI")
                return False
        
        return True


def sample_circles_in_roi(
    roi_mask: np.ndarray,
    image_width: int,
    image_height: int,
    n_circles: int,
    diameter_min_ratio: float = 0.04,
    diameter_max_ratio: float = 0.10,
    max_attempts: int = 100,
    min_distance_factor: float = 1.2
) -> List[Tuple[int, int, float]]:
    """
    편의 함수: ROI 마스크 내부에 원을 배치합니다.
    
    Returns:
        List of (center_x, center_y, radius) tuples
    """
    sampler = CircleSampler(min_distance_factor=min_distance_factor)
    return sampler.sample_circles_in_roi(
        roi_mask, image_width, image_height, n_circles,
        diameter_min_ratio, diameter_max_ratio, max_attempts
    )