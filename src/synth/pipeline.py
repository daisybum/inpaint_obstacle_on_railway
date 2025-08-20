"""
엔드투엔드 합성 데이터셋 생성 파이프라인
철로 이미지 + ROI 마스크 + 프롬프트를 사용하여 YOLO 데이터셋을 생성합니다.
"""

import os
import json
import random
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging
from PIL import Image
import numpy as np
import yaml
from tqdm import tqdm

from .mask_sampler import CircleSampler
from .flux_fill import FluxFiller, create_context_aware_prompt, get_recommended_settings
from .yolo_writer import YOLOLabelWriter
from ..quality.filters import QualityFilter
from ..utils.io import setup_logging, save_metadata
from ..utils.roi_generator import create_railway_roi_mask, apply_roi_mask_by_params

logger = logging.getLogger(__name__)


class SynthDatasetPipeline:
    """합성 데이터셋 생성 파이프라인"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: 파이프라인 설정 딕셔너리
        """
        self.config = config
        
        # 컴포넌트 초기화
        self.circle_sampler = CircleSampler(
            min_distance_factor=config.get('min_distance_factor', 1.2)
        )
        
        self.flux_filler = FluxFiller(
            device=config.get('device', 'cuda'),
            dtype=getattr(torch, config.get('dtype', 'bfloat16')),
            enable_memory_efficient_attention=config.get('enable_memory_efficient_attention', True),
            enable_cpu_offload=config.get('enable_cpu_offload', False)
        )
        
        self.yolo_writer = YOLOLabelWriter(
            class_names=config.get('class_names', ['unknown'])
        )
        
        self.quality_filter = QualityFilter(
            min_laplacian_var=config.get('min_laplacian_var', 100),
            max_noise_ratio=config.get('max_noise_ratio', 0.3),
            min_exposure_ratio=config.get('min_exposure_ratio', 0.1),
            max_exposure_ratio=config.get('max_exposure_ratio', 0.9)
        )
        
        # 프롬프트 로드
        self.prompts = self._load_prompts(config['prompts_path'])
        self.prompt_index = 0
        
        # 통계
        self.stats = {
            'total_processed': 0,
            'successful': 0,
            'failed': 0,
            'quality_filtered': 0,
            'generation_times': [],
            'prompt_usage': {}
        }
    
    def _load_prompts(self, prompts_path: str) -> List[str]:
        """프롬프트 파일을 로드합니다."""
        prompts = []
        try:
            with open(prompts_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        prompts.append(line)
            
            if not prompts:
                raise ValueError("No valid prompts found")
            
            logger.info(f"Loaded {len(prompts)} prompts from {prompts_path}")
            return prompts
            
        except Exception as e:
            logger.error(f"Failed to load prompts from {prompts_path}: {e}")
            raise
    
    def _get_next_prompt(self, use_context: bool = True) -> str:
        """다음 프롬프트를 가져옵니다."""
        if self.config.get('shuffle_prompts', True):
            prompt = random.choice(self.prompts)
        else:
            prompt = self.prompts[self.prompt_index % len(self.prompts)]
            self.prompt_index += 1
        
        # 사용 통계 업데이트
        self.stats['prompt_usage'][prompt] = self.stats['prompt_usage'].get(prompt, 0) + 1
        
        if use_context:
            return create_context_aware_prompt(prompt, self.config.get('context', 'railway track'))
        else:
            return prompt
    
    def process_single_image(
        self,
        background_path: str,
        roi_mask_path: str,
        output_image_path: str,
        output_label_path: str,
        seed: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        단일 이미지를 처리합니다.
        
        Args:
            background_path: 배경 이미지 경로
            roi_mask_path: ROI 마스크 경로
            output_image_path: 출력 이미지 경로
            output_label_path: 출력 라벨 경로
            seed: 랜덤 시드
            
        Returns:
            처리 결과 딕셔너리
        """
        start_time = time.time()
        
        try:
            # 시드 설정
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed)
            
            # 이미지 로드
            background = Image.open(background_path).convert('RGB')
            
            # ROI 마스크 로드 또는 생성
            if roi_mask_path and os.path.exists(roi_mask_path):
                roi_mask = np.array(Image.open(roi_mask_path).convert('L'))
            else:
                # ROI 마스크가 없으면 자동 생성
                image_width, image_height = background.size
                logger.debug(f"ROI mask not found, generating automatically for {background_path}")
                
                roi_params = self.config.get('roi_params', {})
                roi_mask = create_railway_roi_mask(image_width, image_height, **roi_params)
            
            image_width, image_height = background.size
            
            # 원 개수 결정
            min_circles = self.config.get('min_circles', 1)
            max_circles = self.config.get('max_circles', 2)
            n_circles = random.randint(min_circles, max_circles)
            
            # ROI 내부에 원 배치
            circles = self.circle_sampler.sample_circles_in_roi(
                roi_mask=roi_mask,
                image_width=image_width,
                image_height=image_height,
                n_circles=n_circles,
                diameter_min_ratio=self.config.get('diameter_min_ratio', 0.04),
                diameter_max_ratio=self.config.get('diameter_max_ratio', 0.10),
                max_attempts=self.config.get('max_circle_attempts', 100)
            )
            
            if not circles:
                logger.warning(f"No circles could be placed for {background_path}")
                return {
                    'success': False,
                    'error': 'No circles placed',
                    'processing_time': time.time() - start_time
                }
            
            # 인페인트 마스크 생성
            inpaint_mask = self.circle_sampler.create_circle_mask(
                image_width, image_height, circles
            )
            
            # 프롬프트 선택
            prompt = self._get_next_prompt(use_context=True)
            
            # 권장 설정 가져오기
            recommended_settings = get_recommended_settings((image_width, image_height))
            
            # FLUX.1-Fill-dev로 인페인트 실행
            result_image = self.flux_filler.generate(
                image=background,
                mask_image=Image.fromarray(inpaint_mask),
                prompt=prompt,
                negative_prompt=self.config.get('negative_prompt'),
                seed=seed,
                num_inference_steps=self.config.get('num_inference_steps', recommended_settings['num_inference_steps']),
                guidance_scale=self.config.get('guidance_scale', recommended_settings['guidance_scale']),
                max_sequence_length=self.config.get('max_sequence_length', recommended_settings['max_sequence_length'])
            )
            
            # 품질 검사
            if self.config.get('enable_quality_filter', True):
                quality_score = self.quality_filter.evaluate_image(result_image)
                if not self.quality_filter.is_acceptable(result_image):
                    logger.debug(f"Image failed quality check: {quality_score}")
                    self.stats['quality_filtered'] += 1
                    return {
                        'success': False,
                        'error': 'Quality filter failed',
                        'quality_score': quality_score,
                        'processing_time': time.time() - start_time
                    }
            
            # 출력 디렉토리 생성
            os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
            os.makedirs(os.path.dirname(output_label_path), exist_ok=True)
            
            # 이미지 저장
            result_image.save(output_image_path, quality=95, optimize=True)
            
            # YOLO 라벨 저장
            self.yolo_writer.write_yolo_labels(
                output_label_path, circles, image_width, image_height
            )
            
            processing_time = time.time() - start_time
            self.stats['generation_times'].append(processing_time)
            
            return {
                'success': True,
                'circles': circles,
                'prompt': prompt,
                'seed': seed,
                'processing_time': processing_time,
                'quality_score': quality_score if 'quality_score' in locals() else None,
                'num_objects': len(circles)
            }
            
        except Exception as e:
            logger.error(f"Failed to process {background_path}: {e}")
            return {
                'success': False,
                'error': str(e),
                'processing_time': time.time() - start_time
            }
    
    def generate_dataset(
        self,
        background_dir: str,
        roi_mask_dir: str,
        output_root: str,
        train_val_split: float = 0.9,
        max_images: Optional[int] = None
    ) -> None:
        """
        전체 데이터셋을 생성합니다.
        
        Args:
            background_dir: 배경 이미지 디렉토리
            roi_mask_dir: ROI 마스크 디렉토리
            output_root: 출력 루트 디렉토리
            train_val_split: 훈련/검증 분할 비율
            max_images: 최대 처리 이미지 수 (None이면 모든 이미지)
        """
        logger.info("Starting dataset generation...")
        
        # 배경 이미지 목록 수집
        background_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            background_files.extend(Path(background_dir).glob(f'*{ext}'))
            background_files.extend(Path(background_dir).glob(f'*{ext.upper()}'))
        
        if not background_files:
            raise ValueError(f"No background images found in {background_dir}")
        
        # 최대 이미지 수 제한
        if max_images is not None:
            background_files = background_files[:max_images]
        
        logger.info(f"Found {len(background_files)} background images")
        
        # 출력 디렉토리 설정
        train_img_dir = os.path.join(output_root, 'images', 'train')
        val_img_dir = os.path.join(output_root, 'images', 'val')
        train_label_dir = os.path.join(output_root, 'labels', 'train')
        val_label_dir = os.path.join(output_root, 'labels', 'val')
        
        os.makedirs(train_img_dir, exist_ok=True)
        os.makedirs(val_img_dir, exist_ok=True)
        os.makedirs(train_label_dir, exist_ok=True)
        os.makedirs(val_label_dir, exist_ok=True)
        
        # 메타데이터 저장 준비
        metadata_path = os.path.join(output_root, 'metadata.jsonl')
        
        # 진행 상황 추적
        with tqdm(total=len(background_files), desc="Generating dataset") as pbar:
            with open(metadata_path, 'w') as metadata_file:
                
                for i, background_path in enumerate(background_files):
                    # 훈련/검증 분할 결정
                    is_train = random.random() < train_val_split
                    
                    # 출력 경로 설정
                    img_dir = train_img_dir if is_train else val_img_dir
                    label_dir = train_label_dir if is_train else val_label_dir
                    
                    base_name = background_path.stem
                    output_image_path = os.path.join(img_dir, f"{base_name}.jpg")
                    output_label_path = os.path.join(label_dir, f"{base_name}.txt")
                    
                    # ROI 마스크 경로 찾기
                    roi_mask_path = None
                    for ext in ['.png', '.jpg', '.jpeg']:
                        candidate = os.path.join(roi_mask_dir, f"{base_name}{ext}")
                        if os.path.exists(candidate):
                            roi_mask_path = candidate
                            break
                    
                    if roi_mask_path is None:
                        logger.warning(f"ROI mask not found for {base_name}")
                        self.stats['failed'] += 1
                        pbar.update(1)
                        continue
                    
                    # 이미지 처리
                    seed = self.config.get('base_seed', 42) + i if self.config.get('use_deterministic_seeds', False) else None
                    
                    result = self.process_single_image(
                        str(background_path),
                        roi_mask_path,
                        output_image_path,
                        output_label_path,
                        seed
                    )
                    
                    # 통계 업데이트
                    self.stats['total_processed'] += 1
                    if result['success']:
                        self.stats['successful'] += 1
                    else:
                        self.stats['failed'] += 1
                    
                    # 메타데이터 저장
                    metadata = {
                        'image_path': output_image_path,
                        'label_path': output_label_path,
                        'background_path': str(background_path),
                        'roi_mask_path': roi_mask_path,
                        'split': 'train' if is_train else 'val',
                        'index': i,
                        **result
                    }
                    
                    metadata_file.write(json.dumps(metadata, ensure_ascii=False) + '\n')
                    metadata_file.flush()
                    
                    # 진행 상황 업데이트
                    pbar.set_postfix({
                        'Success': self.stats['successful'],
                        'Failed': self.stats['failed'],
                        'Filtered': self.stats['quality_filtered']
                    })
                    pbar.update(1)
        
        # data.yaml 생성
        self.yolo_writer.create_data_yaml(
            os.path.join(output_root, '..', 'data.yaml'),
            data_root=output_root
        )
        
        # 최종 통계 출력
        self._print_final_statistics()
        logger.info(f"Dataset generation completed. Results saved to {output_root}")
    
    def _print_final_statistics(self) -> None:
        """최종 통계를 출력합니다."""
        stats = self.stats
        
        logger.info("=== Dataset Generation Statistics ===")
        logger.info(f"Total processed: {stats['total_processed']}")
        logger.info(f"Successful: {stats['successful']}")
        logger.info(f"Failed: {stats['failed']}")
        logger.info(f"Quality filtered: {stats['quality_filtered']}")
        
        if stats['generation_times']:
            avg_time = np.mean(stats['generation_times'])
            logger.info(f"Average generation time: {avg_time:.2f}s")
        
        # 프롬프트 사용 분포
        if stats['prompt_usage']:
            most_used = max(stats['prompt_usage'].items(), key=lambda x: x[1])
            logger.info(f"Most used prompt: '{most_used[0][:50]}...' ({most_used[1]} times)")
        
        success_rate = stats['successful'] / max(stats['total_processed'], 1) * 100
        logger.info(f"Success rate: {success_rate:.1f}%")


def load_config(config_path: str) -> Dict[str, Any]:
    """설정 파일을 로드합니다."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """메인 실행 함수"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate synthetic YOLO dataset')
    parser.add_argument('--config', required=True, help='Configuration YAML file')
    parser.add_argument('--background_dir', required=True, help='Background images directory')
    parser.add_argument('--roi_mask_dir', required=True, help='ROI masks directory')
    parser.add_argument('--output_root', required=True, help='Output root directory')
    parser.add_argument('--train_val_split', type=float, default=0.9, help='Train/val split ratio')
    parser.add_argument('--max_images', type=int, help='Maximum number of images to process')
    parser.add_argument('--log_level', default='INFO', help='Logging level')
    
    args = parser.parse_args()
    
    # 로깅 설정
    setup_logging(level=args.log_level)
    
    # 설정 로드
    config = load_config(args.config)
    
    # 파이프라인 실행
    pipeline = SynthDatasetPipeline(config)
    pipeline.generate_dataset(
        args.background_dir,
        args.roi_mask_dir,
        args.output_root,
        args.train_val_split,
        args.max_images
    )


if __name__ == '__main__':
    main()