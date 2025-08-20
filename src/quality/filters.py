"""
생성된 이미지의 품질을 평가하고 필터링하는 모듈
"""

import numpy as np
import cv2
from PIL import Image
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class QualityFilter:
    """이미지 품질 평가 및 필터링 클래스"""
    
    def __init__(
        self,
        min_laplacian_var: float = 100.0,
        max_noise_ratio: float = 0.3,
        min_exposure_ratio: float = 0.1,
        max_exposure_ratio: float = 0.9,
        min_contrast: float = 0.2
    ):
        """
        Args:
            min_laplacian_var: 최소 라플라시안 분산 (블러 검출)
            max_noise_ratio: 최대 노이즈 비율
            min_exposure_ratio: 최소 노출 비율 (너무 어두운 이미지 필터)
            max_exposure_ratio: 최대 노출 비율 (너무 밝은 이미지 필터)
            min_contrast: 최소 대비
        """
        self.min_laplacian_var = min_laplacian_var
        self.max_noise_ratio = max_noise_ratio
        self.min_exposure_ratio = min_exposure_ratio
        self.max_exposure_ratio = max_exposure_ratio
        self.min_contrast = min_contrast
    
    def calculate_blur_score(self, image: np.ndarray) -> float:
        """
        라플라시안 분산을 이용한 블러 점수 계산
        
        Args:
            image: 그레이스케일 이미지 배열
            
        Returns:
            블러 점수 (높을수록 선명)
        """
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        return laplacian.var()
    
    def calculate_noise_ratio(self, image: np.ndarray) -> float:
        """
        노이즈 비율 계산 (고주파 성분 분석)
        
        Args:
            image: 그레이스케일 이미지 배열
            
        Returns:
            노이즈 비율 (0-1, 낮을수록 좋음)
        """
        # 가우시안 블러 적용
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        
        # 원본과 블러된 이미지의 차이
        noise = cv2.absdiff(image, blurred)
        
        # 노이즈 비율 계산
        noise_pixels = np.sum(noise > 10)  # 임계값 이상의 픽셀
        total_pixels = image.shape[0] * image.shape[1]
        
        return noise_pixels / total_pixels
    
    def calculate_exposure_ratio(self, image: np.ndarray) -> Dict[str, float]:
        """
        노출 상태 분석
        
        Args:
            image: 그레이스케일 이미지 배열
            
        Returns:
            노출 통계 딕셔너리
        """
        # 히스토그램 계산
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        total_pixels = image.shape[0] * image.shape[1]
        
        # 너무 어두운 픽셀 (0-50)
        dark_pixels = np.sum(hist[:51])
        dark_ratio = dark_pixels / total_pixels
        
        # 너무 밝은 픽셀 (200-255)
        bright_pixels = np.sum(hist[200:])
        bright_ratio = bright_pixels / total_pixels
        
        return {
            'dark_ratio': dark_ratio,
            'bright_ratio': bright_ratio,
            'mean_brightness': np.mean(image) / 255.0
        }
    
    def calculate_contrast(self, image: np.ndarray) -> float:
        """
        대비 계산 (표준편차 기반)
        
        Args:
            image: 그레이스케일 이미지 배열
            
        Returns:
            정규화된 대비 값 (0-1)
        """
        return np.std(image) / 255.0
    
    def evaluate_image(self, image: Image.Image) -> Dict[str, Any]:
        """
        이미지의 전체적인 품질을 평가합니다.
        
        Args:
            image: PIL 이미지
            
        Returns:
            품질 평가 결과 딕셔너리
        """
        # PIL 이미지를 OpenCV 형식으로 변환
        image_array = np.array(image)
        if len(image_array.shape) == 3:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array
        
        # 각종 품질 지표 계산
        blur_score = self.calculate_blur_score(gray)
        noise_ratio = self.calculate_noise_ratio(gray)
        exposure_stats = self.calculate_exposure_ratio(gray)
        contrast = self.calculate_contrast(gray)
        
        # 전체 품질 점수 계산 (0-1, 높을수록 좋음)
        quality_score = self._calculate_overall_quality(
            blur_score, noise_ratio, exposure_stats, contrast
        )
        
        return {
            'blur_score': blur_score,
            'noise_ratio': noise_ratio,
            'exposure_stats': exposure_stats,
            'contrast': contrast,
            'overall_quality': quality_score,
            'acceptable': self._is_acceptable_scores(blur_score, noise_ratio, exposure_stats, contrast)
        }
    
    def _calculate_overall_quality(
        self,
        blur_score: float,
        noise_ratio: float,
        exposure_stats: Dict[str, float],
        contrast: float
    ) -> float:
        """전체 품질 점수 계산"""
        # 각 지표를 0-1로 정규화
        blur_norm = min(blur_score / 500.0, 1.0)  # 500을 최대값으로 가정
        noise_norm = 1.0 - noise_ratio  # 노이즈가 적을수록 좋음
        
        # 노출 점수 (적절한 범위에 있으면 높은 점수)
        dark_penalty = max(0, exposure_stats['dark_ratio'] - 0.1) * 2
        bright_penalty = max(0, exposure_stats['bright_ratio'] - 0.1) * 2
        exposure_norm = 1.0 - dark_penalty - bright_penalty
        exposure_norm = max(0, min(1, exposure_norm))
        
        contrast_norm = min(contrast / 0.5, 1.0)  # 0.5를 최대 대비로 가정
        
        # 가중 평균
        weights = [0.3, 0.2, 0.3, 0.2]  # blur, noise, exposure, contrast
        scores = [blur_norm, noise_norm, exposure_norm, contrast_norm]
        
        return sum(w * s for w, s in zip(weights, scores))
    
    def _is_acceptable_scores(
        self,
        blur_score: float,
        noise_ratio: float,
        exposure_stats: Dict[str, float],
        contrast: float
    ) -> bool:
        """개별 점수들로 허용 가능한지 판단"""
        # 블러 체크
        if blur_score < self.min_laplacian_var:
            return False
        
        # 노이즈 체크
        if noise_ratio > self.max_noise_ratio:
            return False
        
        # 노출 체크
        if (exposure_stats['dark_ratio'] > self.max_exposure_ratio or
            exposure_stats['bright_ratio'] > self.max_exposure_ratio):
            return False
        
        # 대비 체크
        if contrast < self.min_contrast:
            return False
        
        return True
    
    def is_acceptable(self, image: Image.Image) -> bool:
        """
        이미지가 품질 기준을 만족하는지 확인합니다.
        
        Args:
            image: PIL 이미지
            
        Returns:
            품질 기준을 만족하면 True
        """
        evaluation = self.evaluate_image(image)
        return evaluation['acceptable']
    
    def filter_images(self, images: list, return_scores: bool = False):
        """
        이미지 리스트를 필터링합니다.
        
        Args:
            images: PIL 이미지 리스트
            return_scores: 점수도 함께 반환할지 여부
            
        Returns:
            필터링된 이미지들 (및 점수들)
        """
        filtered_images = []
        scores = []
        
        for image in images:
            evaluation = self.evaluate_image(image)
            if evaluation['acceptable']:
                filtered_images.append(image)
                if return_scores:
                    scores.append(evaluation)
        
        logger.info(f"Filtered {len(filtered_images)} out of {len(images)} images")
        
        if return_scores:
            return filtered_images, scores
        else:
            return filtered_images


def create_default_filter() -> QualityFilter:
    """기본 품질 필터를 생성합니다."""
    return QualityFilter(
        min_laplacian_var=100.0,
        max_noise_ratio=0.3,
        min_exposure_ratio=0.1,
        max_exposure_ratio=0.9,
        min_contrast=0.2
    )


def evaluate_image_quality(image: Image.Image) -> Dict[str, Any]:
    """
    편의 함수: 이미지 품질을 평가합니다.
    
    Args:
        image: PIL 이미지
        
    Returns:
        품질 평가 결과
    """
    filter = create_default_filter()
    return filter.evaluate_image(image)