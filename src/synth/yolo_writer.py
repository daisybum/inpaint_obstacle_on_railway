"""
YOLO 형식 라벨 작성 모듈
"""

import os
from typing import List, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)


class YOLOLabelWriter:
    """YOLO 형식 라벨을 작성하는 클래스"""
    
    def __init__(self, class_names: List[str] = None):
        """
        Args:
            class_names: 클래스 이름 리스트 (기본값: ["unknown"])
        """
        self.class_names = class_names or ["unknown"]
        self.class_to_id = {name: idx for idx, name in enumerate(self.class_names)}
    
    def circles_to_yolo_boxes(
        self,
        circles: List[Tuple[int, int, float]],
        image_width: int,
        image_height: int,
        class_name: str = "unknown"
    ) -> List[Dict[str, float]]:
        """
        원들을 YOLO 형식의 바운딩 박스로 변환합니다.
        
        Args:
            circles: (center_x, center_y, radius) 리스트
            image_width: 이미지 가로 크기
            image_height: 이미지 세로 크기
            class_name: 클래스 이름
            
        Returns:
            YOLO 박스 정보 리스트 [{"class_id": int, "x_center": float, "y_center": float, "width": float, "height": float}]
        """
        if class_name not in self.class_to_id:
            raise ValueError(f"Unknown class name: {class_name}. Available classes: {list(self.class_to_id.keys())}")
        
        class_id = self.class_to_id[class_name]
        yolo_boxes = []
        
        for center_x, center_y, radius in circles:
            # 원의 외접 정사각형을 바운딩 박스로 사용
            diameter = 2 * radius
            
            # YOLO 형식: 정규화된 좌표 (0-1 범위)
            x_center_norm = center_x / image_width
            y_center_norm = center_y / image_height
            width_norm = diameter / image_width
            height_norm = diameter / image_height
            
            # 좌표가 유효 범위 내에 있는지 확인
            if not (0 <= x_center_norm <= 1 and 0 <= y_center_norm <= 1):
                logger.warning(f"Circle center ({center_x}, {center_y}) is outside image bounds")
                continue
            
            if width_norm > 1 or height_norm > 1:
                logger.warning(f"Circle with radius {radius} is larger than image")
                continue
            
            yolo_boxes.append({
                "class_id": class_id,
                "x_center": x_center_norm,
                "y_center": y_center_norm,
                "width": width_norm,
                "height": height_norm
            })
        
        return yolo_boxes
    
    def write_yolo_labels(
        self,
        label_path: str,
        circles: List[Tuple[int, int, float]],
        image_width: int,
        image_height: int,
        class_name: str = "unknown"
    ) -> None:
        """
        YOLO 라벨을 파일에 저장합니다.
        
        Args:
            label_path: 라벨 파일 경로 (.txt)
            circles: (center_x, center_y, radius) 리스트
            image_width: 이미지 가로 크기
            image_height: 이미지 세로 크기
            class_name: 클래스 이름
        """
        # 디렉토리 생성
        os.makedirs(os.path.dirname(label_path), exist_ok=True)
        
        # YOLO 박스 변환
        yolo_boxes = self.circles_to_yolo_boxes(
            circles, image_width, image_height, class_name
        )
        
        # 라벨 파일 작성
        with open(label_path, 'w') as f:
            for box in yolo_boxes:
                line = f"{box['class_id']} {box['x_center']:.6f} {box['y_center']:.6f} {box['width']:.6f} {box['height']:.6f}"
                f.write(line + '\n')
        
        logger.debug(f"Wrote {len(yolo_boxes)} labels to {label_path}")
    
    def create_data_yaml(
        self,
        yaml_path: str,
        train_images_path: str = "images/train",
        val_images_path: str = "images/val",
        data_root: str = "./data/yolo"
    ) -> None:
        """
        YOLO 학습용 data.yaml 파일을 생성합니다.
        
        Args:
            yaml_path: data.yaml 파일 경로
            train_images_path: 훈련 이미지 상대 경로
            val_images_path: 검증 이미지 상대 경로
            data_root: 데이터 루트 경로
        """
        yaml_content = f"""# YOLO Unknown Object Dataset
path: {data_root}
train: {train_images_path}
val: {val_images_path}

# Classes
names: {self.class_names}
"""
        
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)
        
        logger.info(f"Created data.yaml at {yaml_path}")


def write_yolo_labels(
    label_path: str,
    circles: List[Tuple[int, int, float]],
    image_width: int,
    image_height: int,
    class_names: List[str] = None
) -> None:
    """
    편의 함수: YOLO 라벨을 파일에 저장합니다.
    
    Args:
        label_path: 라벨 파일 경로 (.txt)
        circles: (center_x, center_y, radius) 리스트
        image_width: 이미지 가로 크기
        image_height: 이미지 세로 크기
        class_names: 클래스 이름 리스트 (기본값: ["unknown"])
    """
    writer = YOLOLabelWriter(class_names)
    writer.write_yolo_labels(label_path, circles, image_width, image_height)


def validate_yolo_labels(
    label_path: str,
    image_width: int,
    image_height: int
) -> bool:
    """
    YOLO 라벨 파일이 유효한지 검증합니다.
    
    Args:
        label_path: 라벨 파일 경로
        image_width: 이미지 가로 크기
        image_height: 이미지 세로 크기
        
    Returns:
        유효하면 True
    """
    if not os.path.exists(label_path):
        logger.error(f"Label file not found: {label_path}")
        return False
    
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) != 5:
                logger.error(f"Invalid format at line {line_num}: expected 5 values, got {len(parts)}")
                return False
            
            try:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # 좌표 범위 확인
                if not (0 <= x_center <= 1):
                    logger.error(f"Invalid x_center at line {line_num}: {x_center}")
                    return False
                if not (0 <= y_center <= 1):
                    logger.error(f"Invalid y_center at line {line_num}: {y_center}")
                    return False
                if not (0 < width <= 1):
                    logger.error(f"Invalid width at line {line_num}: {width}")
                    return False
                if not (0 < height <= 1):
                    logger.error(f"Invalid height at line {line_num}: {height}")
                    return False
                
                # 클래스 ID 확인
                if class_id < 0:
                    logger.error(f"Invalid class_id at line {line_num}: {class_id}")
                    return False
                
            except ValueError as e:
                logger.error(f"Invalid number format at line {line_num}: {e}")
                return False
        
        return True
        
    except Exception as e:
        logger.error(f"Error validating label file {label_path}: {e}")
        return False


def get_label_statistics(label_path: str) -> Dict[str, Any]:
    """
    라벨 파일의 통계 정보를 반환합니다.
    
    Args:
        label_path: 라벨 파일 경로
        
    Returns:
        통계 정보 딕셔너리
    """
    if not os.path.exists(label_path):
        return {"error": "File not found"}
    
    try:
        with open(label_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        
        if not lines:
            return {"num_objects": 0}
        
        boxes = []
        class_counts = {}
        
        for line in lines:
            parts = line.split()
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            
            boxes.append((x_center, y_center, width, height))
            class_counts[class_id] = class_counts.get(class_id, 0) + 1
        
        # 크기 통계
        widths = [box[2] for box in boxes]
        heights = [box[3] for box in boxes]
        
        stats = {
            "num_objects": len(boxes),
            "class_distribution": class_counts,
            "size_stats": {
                "width": {
                    "min": min(widths),
                    "max": max(widths),
                    "mean": sum(widths) / len(widths)
                },
                "height": {
                    "min": min(heights),
                    "max": max(heights),
                    "mean": sum(heights) / len(heights)
                }
            }
        }
        
        return stats
        
    except Exception as e:
        return {"error": str(e)}