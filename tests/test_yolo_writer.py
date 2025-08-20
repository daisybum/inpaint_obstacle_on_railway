"""
yolo_writer 모듈 테스트
"""

import unittest
import tempfile
import os
from pathlib import Path

from src.synth.yolo_writer import YOLOLabelWriter, write_yolo_labels, validate_yolo_labels


class TestYOLOLabelWriter(unittest.TestCase):
    
    def setUp(self):
        """테스트 데이터 준비"""
        self.writer = YOLOLabelWriter()
        self.image_width = 640
        self.image_height = 480
        
        # 테스트용 원들
        self.circles = [
            (320, 240, 50),  # 중앙에 반지름 50인 원
            (160, 120, 30),  # 왼쪽 위에 반지름 30인 원
        ]
    
    def test_circles_to_yolo_boxes(self):
        """원을 YOLO 박스로 변환 테스트"""
        yolo_boxes = self.writer.circles_to_yolo_boxes(
            self.circles,
            self.image_width,
            self.image_height
        )
        
        self.assertEqual(len(yolo_boxes), 2)
        
        # 첫 번째 박스 확인 (중앙 원)
        box1 = yolo_boxes[0]
        self.assertEqual(box1['class_id'], 0)
        self.assertAlmostEqual(box1['x_center'], 320/640, places=6)  # 0.5
        self.assertAlmostEqual(box1['y_center'], 240/480, places=6)  # 0.5
        self.assertAlmostEqual(box1['width'], 100/640, places=6)     # 2*50/640
        self.assertAlmostEqual(box1['height'], 100/480, places=6)    # 2*50/480
        
        # 두 번째 박스 확인 (왼쪽 위 원)
        box2 = yolo_boxes[1]
        self.assertEqual(box2['class_id'], 0)
        self.assertAlmostEqual(box2['x_center'], 160/640, places=6)  # 0.25
        self.assertAlmostEqual(box2['y_center'], 120/480, places=6)  # 0.25
        self.assertAlmostEqual(box2['width'], 60/640, places=6)      # 2*30/640
        self.assertAlmostEqual(box2['height'], 60/480, places=6)     # 2*30/480
    
    def test_write_yolo_labels(self):
        """YOLO 라벨 파일 작성 테스트"""
        with tempfile.TemporaryDirectory() as temp_dir:
            label_path = os.path.join(temp_dir, "test.txt")
            
            self.writer.write_yolo_labels(
                label_path,
                self.circles,
                self.image_width,
                self.image_height
            )
            
            # 파일이 생성되었는지 확인
            self.assertTrue(os.path.exists(label_path))
            
            # 파일 내용 확인
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            self.assertEqual(len(lines), 2)
            
            # 첫 번째 라인 확인
            parts1 = lines[0].strip().split()
            self.assertEqual(len(parts1), 5)
            self.assertEqual(parts1[0], '0')  # class_id
            self.assertAlmostEqual(float(parts1[1]), 0.5, places=5)      # x_center
            self.assertAlmostEqual(float(parts1[2]), 0.5, places=5)      # y_center
            self.assertAlmostEqual(float(parts1[3]), 100/640, places=5)  # width
            self.assertAlmostEqual(float(parts1[4]), 100/480, places=5)  # height
    
    def test_create_data_yaml(self):
        """data.yaml 파일 생성 테스트"""
        with tempfile.TemporaryDirectory() as temp_dir:
            yaml_path = os.path.join(temp_dir, "data.yaml")
            
            self.writer.create_data_yaml(yaml_path)
            
            # 파일이 생성되었는지 확인
            self.assertTrue(os.path.exists(yaml_path))
            
            # 파일 내용 확인
            with open(yaml_path, 'r') as f:
                content = f.read()
            
            self.assertIn("path:", content)
            self.assertIn("train:", content)
            self.assertIn("val:", content)
            self.assertIn("names:", content)
            self.assertIn("unknown", content)
    
    def test_convenience_function(self):
        """편의 함수 테스트"""
        with tempfile.TemporaryDirectory() as temp_dir:
            label_path = os.path.join(temp_dir, "test.txt")
            
            write_yolo_labels(
                label_path,
                self.circles,
                self.image_width,
                self.image_height
            )
            
            self.assertTrue(os.path.exists(label_path))
    
    def test_validate_yolo_labels(self):
        """YOLO 라벨 검증 테스트"""
        with tempfile.TemporaryDirectory() as temp_dir:
            # 유효한 라벨 파일 생성
            valid_label_path = os.path.join(temp_dir, "valid.txt")
            with open(valid_label_path, 'w') as f:
                f.write("0 0.5 0.5 0.1 0.1\n")
                f.write("0 0.3 0.3 0.05 0.05\n")
            
            self.assertTrue(
                validate_yolo_labels(valid_label_path, self.image_width, self.image_height)
            )
            
            # 무효한 라벨 파일 생성 (좌표가 범위 밖)
            invalid_label_path = os.path.join(temp_dir, "invalid.txt")
            with open(invalid_label_path, 'w') as f:
                f.write("0 1.5 0.5 0.1 0.1\n")  # x_center > 1
            
            self.assertFalse(
                validate_yolo_labels(invalid_label_path, self.image_width, self.image_height)
            )
    
    def test_custom_class_names(self):
        """사용자 정의 클래스명 테스트"""
        custom_writer = YOLOLabelWriter(class_names=["obstacle", "debris"])
        
        # "obstacle" 클래스로 박스 생성
        yolo_boxes = custom_writer.circles_to_yolo_boxes(
            [(320, 240, 50)],
            self.image_width,
            self.image_height,
            class_name="obstacle"
        )
        
        self.assertEqual(len(yolo_boxes), 1)
        self.assertEqual(yolo_boxes[0]['class_id'], 0)  # "obstacle"의 ID
        
        # "debris" 클래스로 박스 생성
        yolo_boxes = custom_writer.circles_to_yolo_boxes(
            [(160, 120, 30)],
            self.image_width,
            self.image_height,
            class_name="debris"
        )
        
        self.assertEqual(len(yolo_boxes), 1)
        self.assertEqual(yolo_boxes[0]['class_id'], 1)  # "debris"의 ID
    
    def test_invalid_class_name(self):
        """존재하지 않는 클래스명 테스트"""
        with self.assertRaises(ValueError):
            self.writer.circles_to_yolo_boxes(
                [(320, 240, 50)],
                self.image_width,
                self.image_height,
                class_name="nonexistent_class"
            )
    
    def test_boundary_circles(self):
        """경계 근처 원들 테스트"""
        # 이미지 경계 밖의 원 (필터링되어야 함)
        boundary_circles = [
            (-10, 240, 50),   # 왼쪽 경계 밖
            (650, 240, 50),   # 오른쪽 경계 밖
            (320, -10, 50),   # 위쪽 경계 밖
            (320, 490, 50),   # 아래쪽 경계 밖
        ]
        
        yolo_boxes = self.writer.circles_to_yolo_boxes(
            boundary_circles,
            self.image_width,
            self.image_height
        )
        
        # 모든 원이 필터링되어야 함
        self.assertEqual(len(yolo_boxes), 0)


if __name__ == '__main__':
    unittest.main()