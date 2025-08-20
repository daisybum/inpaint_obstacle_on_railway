#!/usr/bin/env python3
"""
철로 이미지들에 대해 사다리꼴 ROI 마스크를 일괄 생성하는 스크립트
"""

import argparse
import os
import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.roi_generator import (
    create_roi_masks_for_images, 
    RAILWAY_ROI_PRESETS,
    visualize_roi_on_image,
    create_railway_roi_mask
)
from src.utils.io import setup_logging, get_file_list
from PIL import Image
import logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description='철로 이미지들에 대해 사다리꼴 ROI 마스크를 일괄 생성'
    )
    
    parser.add_argument(
        '--input_dir', '-i',
        required=True,
        help='입력 이미지 디렉토리'
    )
    
    parser.add_argument(
        '--output_dir', '-o',
        required=True,
        help='ROI 마스크 출력 디렉토리'
    )
    
    parser.add_argument(
        '--preset', '-p',
        choices=list(RAILWAY_ROI_PRESETS.keys()),
        default='default',
        help=f'ROI 프리셋 선택 (기본값: default)'
    )
    
    parser.add_argument(
        '--visualize', '-v',
        action='store_true',
        help='시각화 이미지도 함께 생성'
    )
    
    # 사용자 정의 ROI 파라미터
    parser.add_argument('--bottom_x1_ratio', type=float, help='하단 좌측 x 비율 (0~1)')
    parser.add_argument('--bottom_x2_ratio', type=float, help='하단 우측 x 비율 (0~1)')
    parser.add_argument('--top_x1_ratio', type=float, help='상단 좌측 x 비율 (0~1)')
    parser.add_argument('--top_x2_ratio', type=float, help='상단 우측 x 비율 (0~1)')
    parser.add_argument('--top_y_ratio', type=float, help='상단 y 비율 (0~1)')
    
    parser.add_argument(
        '--extensions',
        nargs='+',
        default=['.jpg', '.jpeg', '.png', '.bmp'],
        help='처리할 이미지 확장자들'
    )
    
    parser.add_argument(
        '--log_level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='로깅 레벨'
    )
    
    args = parser.parse_args()
    
    # 로깅 설정
    setup_logging(level=args.log_level)
    
    # 입력 디렉토리 확인
    if not os.path.exists(args.input_dir):
        logger.error(f"입력 디렉토리가 존재하지 않습니다: {args.input_dir}")
        return 1
    
    # 이미지 파일 목록 가져오기
    image_files = get_file_list(args.input_dir, args.extensions)
    
    if not image_files:
        logger.error(f"입력 디렉토리에서 이미지를 찾을 수 없습니다: {args.input_dir}")
        return 1
    
    logger.info(f"총 {len(image_files)}개 이미지를 처리합니다")
    
    # ROI 파라미터 결정
    roi_params = {}
    
    # 사용자 정의 파라미터가 있으면 사용
    custom_params = {
        'bottom_x1_ratio': args.bottom_x1_ratio,
        'bottom_x2_ratio': args.bottom_x2_ratio,
        'top_x1_ratio': args.top_x1_ratio,
        'top_x2_ratio': args.top_x2_ratio,
        'top_y_ratio': args.top_y_ratio
    }
    
    has_custom_params = any(v is not None for v in custom_params.values())
    
    if has_custom_params:
        # 사용자 정의 파라미터 사용
        for key, value in custom_params.items():
            if value is not None:
                roi_params[key] = value
        logger.info(f"사용자 정의 ROI 파라미터 사용: {roi_params}")
    else:
        # 프리셋 사용
        roi_params = RAILWAY_ROI_PRESETS[args.preset].copy()
        logger.info(f"ROI 프리셋 '{args.preset}' 사용: {roi_params}")
    
    # ROI 마스크 일괄 생성
    try:
        create_roi_masks_for_images(
            image_files,
            args.output_dir,
            roi_params,
            save_visualization=args.visualize
        )
        
        logger.info(f"ROI 마스크 생성 완료: {args.output_dir}")
        
        if args.visualize:
            logger.info(f"시각화 이미지 저장됨: {args.output_dir}/visualizations")
        
        # 통계 출력
        mask_files = get_file_list(args.output_dir, ['.png'])
        logger.info(f"생성된 마스크 파일 수: {len(mask_files)}")
        
        return 0
        
    except Exception as e:
        logger.error(f"ROI 마스크 생성 중 오류 발생: {e}")
        return 1


def preview_roi_params():
    """ROI 파라미터 프리뷰 함수"""
    print("사용 가능한 ROI 프리셋들:")
    print("=" * 50)
    
    for preset_name, params in RAILWAY_ROI_PRESETS.items():
        print(f"\n{preset_name}:")
        for key, value in params.items():
            print(f"  {key}: {value}")
    
    print("\n" + "=" * 50)
    print("사용 예시:")
    print("python scripts/create_roi_masks.py -i data/backgrounds -o data/roi_masks --preset default --visualize")
    print("python scripts/create_roi_masks.py -i data/backgrounds -o data/roi_masks --bottom_x1_ratio 0.25 --bottom_x2_ratio 0.7")


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] in ['--help-presets', '-hp']:
        preview_roi_params()
    else:
        exit_code = main()
        sys.exit(exit_code)