"""
roi_generator 모듈 테스트
"""

import unittest
import numpy as np
import tempfile
import os
from PIL import Image

from src.utils.roi_generator import (
    apply_roi_mask_by_params,
    create_railway_roi_mask,
    create_roi_mask_from_preset,
    get_roi_statistics,
    visualize_roi_on_image,
    RAILWAY_ROI_PRESETS
)


class TestROIGenerator(unittest.TestCase):
    
    def setUp(self):
        """테스트 데이터 준비"""
        self.width = 640
        self.height = 480
        self.test_mask = np.ones((self.height, self.width), dtype=np.uint8)
    
    def test_apply_roi_mask_by_params_default(self):
        """기본 파라미터로 ROI 마스크 적용 테스트"""
        masked, pts = apply_roi_mask_by_params(self.test_mask)
        
        # 결과 형태 확인
        self.assertEqual(masked.shape, (self.height, self.width))
        self.assertEqual(pts.shape, (4, 2))  # 4개 꼭짓점, 각각 (x, y)
        
        # 꼭짓점이 올바른 범위 내에 있는지 확인
        self.assertTrue(np.all(pts[:, 0] >= 0))  # x >= 0
        self.assertTrue(np.all(pts[:, 0] < self.width))  # x < width
        self.assertTrue(np.all(pts[:, 1] >= 0))  # y >= 0
        self.assertTrue(np.all(pts[:, 1] < self.height))  # y < height
        
        # ROI 영역이 존재하는지 확인
        self.assertGreater(np.sum(masked), 0)
        self.assertLess(np.sum(masked), self.width * self.height)  # 전체보다는 작아야 함
    
    def test_apply_roi_mask_by_params_custom(self):
        """사용자 정의 파라미터로 ROI 마스크 적용 테스트"""
        masked, pts = apply_roi_mask_by_params(
            self.test_mask,
            bottom_x1_ratio=0.2,
            bottom_x2_ratio=0.8,
            top_x1_ratio=0.4,
            top_x2_ratio=0.6,
            top_y_ratio=0.5
        )
        
        # 예상 좌표 계산
        expected_x1_bot = int(self.width * 0.2)
        expected_x2_bot = int(self.width * 0.8)
        expected_x1_top = int(self.width * 0.4)
        expected_x2_top = int(self.width * 0.6)
        expected_top_y = int(self.height * 0.5)
        expected_bottom_y = self.height - 1
        
        # 꼭짓점 확인
        expected_pts = np.array([
            [expected_x1_bot, expected_bottom_y],
            [expected_x2_bot, expected_bottom_y],
            [expected_x2_top, expected_top_y],
            [expected_x1_top, expected_top_y]
        ], dtype=np.int32)
        
        np.testing.assert_array_equal(pts, expected_pts)
    
    def test_create_railway_roi_mask(self):
        """철로 ROI 마스크 생성 테스트"""
        roi_mask = create_railway_roi_mask(self.width, self.height)
        
        # 형태 확인
        self.assertEqual(roi_mask.shape, (self.height, self.width))
        self.assertEqual(roi_mask.dtype, np.uint8)
        
        # 값 범위 확인 (0 또는 255)
        unique_values = np.unique(roi_mask)
        self.assertTrue(np.all(np.isin(unique_values, [0, 255])))
        
        # ROI 영역이 존재하는지 확인
        self.assertGreater(np.sum(roi_mask == 255), 0)
        self.assertGreater(np.sum(roi_mask == 0), 0)
    
    def test_create_roi_mask_from_preset(self):
        """프리셋을 사용한 ROI 마스크 생성 테스트"""
        for preset_name in RAILWAY_ROI_PRESETS.keys():
            with self.subTest(preset=preset_name):
                roi_mask = create_roi_mask_from_preset(
                    self.width, self.height, preset_name
                )
                
                self.assertEqual(roi_mask.shape, (self.height, self.width))
                self.assertGreater(np.sum(roi_mask == 255), 0)
    
    def test_invalid_preset(self):
        """존재하지 않는 프리셋 테스트"""
        # 존재하지 않는 프리셋을 사용해도 기본값으로 처리되어야 함
        roi_mask = create_roi_mask_from_preset(
            self.width, self.height, 'nonexistent_preset'
        )
        
        self.assertEqual(roi_mask.shape, (self.height, self.width))
        self.assertGreater(np.sum(roi_mask == 255), 0)
    
    def test_get_roi_statistics(self):
        """ROI 통계 계산 테스트"""
        roi_mask = create_railway_roi_mask(self.width, self.height)
        stats = get_roi_statistics(roi_mask)
        
        # 필수 키들이 존재하는지 확인
        required_keys = ['total_pixels', 'roi_pixels', 'roi_ratio', 'bbox']
        for key in required_keys:
            self.assertIn(key, stats)
        
        # 값들이 올바른 범위에 있는지 확인
        self.assertEqual(stats['total_pixels'], self.width * self.height)
        self.assertGreater(stats['roi_pixels'], 0)
        self.assertLessEqual(stats['roi_pixels'], stats['total_pixels'])
        self.assertGreater(stats['roi_ratio'], 0)
        self.assertLessEqual(stats['roi_ratio'], 1)
        
        # 바운딩 박스 확인
        bbox = stats['bbox']
        bbox_keys = ['min_x', 'min_y', 'max_x', 'max_y', 'width', 'height']
        for key in bbox_keys:
            self.assertIn(key, bbox)
        
        self.assertGreaterEqual(bbox['min_x'], 0)
        self.assertGreaterEqual(bbox['min_y'], 0)
        self.assertLess(bbox['max_x'], self.width)
        self.assertLess(bbox['max_y'], self.height)
        self.assertGreater(bbox['width'], 0)
        self.assertGreater(bbox['height'], 0)
    
    def test_visualize_roi_on_image(self):
        """ROI 시각화 테스트"""
        # 테스트용 이미지 생성
        test_image = Image.new('RGB', (self.width, self.height), color='blue')
        roi_mask = create_railway_roi_mask(self.width, self.height)
        
        # 시각화 실행
        vis_image = visualize_roi_on_image(test_image, roi_mask)
        
        # 결과 확인
        self.assertIsInstance(vis_image, Image.Image)
        self.assertEqual(vis_image.size, (self.width, self.height))
        self.assertEqual(vis_image.mode, 'RGB')
    
    def test_roi_presets_validity(self):
        """모든 ROI 프리셋이 유효한지 테스트"""
        for preset_name, params in RAILWAY_ROI_PRESETS.items():
            with self.subTest(preset=preset_name):
                # 필수 파라미터가 모두 있는지 확인
                required_params = [
                    'bottom_x1_ratio', 'bottom_x2_ratio',
                    'top_x1_ratio', 'top_x2_ratio', 'top_y_ratio'
                ]
                
                for param in required_params:
                    self.assertIn(param, params)
                    self.assertIsInstance(params[param], (int, float))
                    self.assertGreaterEqual(params[param], 0)
                    self.assertLessEqual(params[param], 1)
                
                # 논리적 제약 확인
                self.assertLess(params['bottom_x1_ratio'], params['bottom_x2_ratio'])
                self.assertLess(params['top_x1_ratio'], params['top_x2_ratio'])
                self.assertLess(params['top_y_ratio'], 1.0)
    
    def test_trapezoid_shape(self):
        """사다리꼴 모양이 올바르게 생성되는지 테스트"""
        masked, pts = apply_roi_mask_by_params(
            self.test_mask,
            bottom_x1_ratio=0.2,
            bottom_x2_ratio=0.8,
            top_x1_ratio=0.4,
            top_x2_ratio=0.6,
            top_y_ratio=0.3
        )
        
        # 하단이 상단보다 넓은지 확인 (일반적인 철로 원근법)
        bottom_width = pts[1][0] - pts[0][0]  # x2_bot - x1_bot
        top_width = pts[2][0] - pts[3][0]     # x2_top - x1_top
        
        self.assertGreater(bottom_width, top_width)
        
        # 상단 y가 하단 y보다 작은지 확인 (위쪽이 더 작은 y값)
        self.assertLess(pts[2][1], pts[1][1])  # top_y < bottom_y
        self.assertLess(pts[3][1], pts[0][1])  # top_y < bottom_y
    
    def test_empty_mask(self):
        """빈 마스크 처리 테스트"""
        empty_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        masked, pts = apply_roi_mask_by_params(empty_mask)
        
        # 빈 마스크에 ROI를 적용해도 여전히 비어있어야 함
        self.assertEqual(np.sum(masked), 0)
        
        # 하지만 꼭짓점은 정상적으로 계산되어야 함
        self.assertEqual(pts.shape, (4, 2))


if __name__ == '__main__':
    unittest.main()