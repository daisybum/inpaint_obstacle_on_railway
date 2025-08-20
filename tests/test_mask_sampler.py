"""
mask_sampler 모듈 테스트
"""

import unittest
import numpy as np
from PIL import Image
import cv2

from src.synth.mask_sampler import CircleSampler, sample_circles_in_roi


class TestCircleSampler(unittest.TestCase):
    
    def setUp(self):
        """테스트 데이터 준비"""
        self.sampler = CircleSampler()
        
        # 테스트용 ROI 마스크 생성 (중앙에 사각형 영역)
        self.image_width = 640
        self.image_height = 480
        self.roi_mask = np.zeros((self.image_height, self.image_width), dtype=np.uint8)
        
        # 중앙 영역을 ROI로 설정
        x1, y1 = 160, 120  # 25% 지점
        x2, y2 = 480, 360  # 75% 지점
        self.roi_mask[y1:y2, x1:x2] = 255
    
    def test_sample_single_circle(self):
        """단일 원 배치 테스트"""
        circles = self.sampler.sample_circles_in_roi(
            self.roi_mask,
            self.image_width,
            self.image_height,
            n_circles=1,
            diameter_min_ratio=0.05,
            diameter_max_ratio=0.1
        )
        
        self.assertEqual(len(circles), 1)
        
        cx, cy, r = circles[0]
        
        # 원이 이미지 경계 내부에 있는지 확인
        self.assertGreaterEqual(cx - r, 0)
        self.assertLess(cx + r, self.image_width)
        self.assertGreaterEqual(cy - r, 0)
        self.assertLess(cy + r, self.image_height)
        
        # 원의 중심이 ROI 내부에 있는지 확인
        self.assertEqual(self.roi_mask[int(cy), int(cx)], 255)
        
        # 반지름이 적절한 범위에 있는지 확인
        expected_min_r = 0.05 * self.image_width / 2
        expected_max_r = 0.1 * self.image_width / 2
        self.assertGreaterEqual(r, expected_min_r)
        self.assertLessEqual(r, expected_max_r)
    
    def test_sample_multiple_circles(self):
        """다중 원 배치 테스트"""
        circles = self.sampler.sample_circles_in_roi(
            self.roi_mask,
            self.image_width,
            self.image_height,
            n_circles=2,
            diameter_min_ratio=0.04,
            diameter_max_ratio=0.08
        )
        
        # 원이 2개 배치되었는지 확인 (또는 더 적을 수 있음)
        self.assertLessEqual(len(circles), 2)
        self.assertGreater(len(circles), 0)
        
        if len(circles) == 2:
            # 두 원 사이의 거리 확인
            cx1, cy1, r1 = circles[0]
            cx2, cy2, r2 = circles[1]
            
            distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
            min_distance = self.sampler.min_distance_factor * (r1 + r2)
            
            self.assertGreaterEqual(distance, min_distance)
    
    def test_create_circle_mask(self):
        """원 마스크 생성 테스트"""
        circles = [(320, 240, 50)]  # 중앙에 반지름 50인 원
        
        mask = self.sampler.create_circle_mask(
            self.image_width,
            self.image_height,
            circles
        )
        
        self.assertEqual(mask.shape, (self.image_height, self.image_width))
        
        # 원 중심은 255여야 함
        self.assertEqual(mask[240, 320], 255)
        
        # 원 외부는 0이어야 함
        self.assertEqual(mask[240, 200], 0)  # 원 왼쪽 외부
        self.assertEqual(mask[240, 440], 0)  # 원 오른쪽 외부
    
    def test_validate_circles(self):
        """원 검증 테스트"""
        # 유효한 원
        valid_circles = [(320, 240, 30)]
        self.assertTrue(
            self.sampler.validate_circles(
                valid_circles,
                self.roi_mask,
                self.image_width,
                self.image_height
            )
        )
        
        # 이미지 경계 밖의 원
        invalid_circles = [(50, 50, 60)]  # 반지름이 너무 커서 경계 밖으로 나감
        self.assertFalse(
            self.sampler.validate_circles(
                invalid_circles,
                self.roi_mask,
                self.image_width,
                self.image_height
            )
        )
    
    def test_empty_roi(self):
        """빈 ROI 마스크 테스트"""
        empty_roi = np.zeros((self.image_height, self.image_width), dtype=np.uint8)
        
        circles = self.sampler.sample_circles_in_roi(
            empty_roi,
            self.image_width,
            self.image_height,
            n_circles=1
        )
        
        self.assertEqual(len(circles), 0)
    
    def test_convenience_function(self):
        """편의 함수 테스트"""
        circles = sample_circles_in_roi(
            self.roi_mask,
            self.image_width,
            self.image_height,
            n_circles=1
        )
        
        self.assertIsInstance(circles, list)
        if len(circles) > 0:
            self.assertEqual(len(circles[0]), 3)  # (cx, cy, r)


if __name__ == '__main__':
    unittest.main()