"""
FLUX.1-Fill-dev 인페인트 파이프라인 래퍼
"""

import torch
from PIL import Image
from diffusers import FluxFillPipeline
from typing import Optional, Union
import logging
import time

logger = logging.getLogger(__name__)


class FluxFiller:
    """FLUX.1-Fill-dev 인페인트 파이프라인 래퍼 클래스"""
    
    def __init__(
        self,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        enable_memory_efficient_attention: bool = True,
        enable_cpu_offload: bool = False
    ):
        """
        FLUX.1-Fill-dev 파이프라인을 초기화합니다.
        
        Args:
            device: 사용할 디바이스 ("cuda", "cpu")
            dtype: 모델 데이터 타입 (torch.bfloat16, torch.float16, torch.float32)
            enable_memory_efficient_attention: 메모리 효율적 어텐션 사용 여부
            enable_cpu_offload: CPU 오프로드 사용 여부 (VRAM 절약)
        """
        self.device = device
        self.dtype = dtype
        
        logger.info(f"Loading FLUX.1-Fill-dev pipeline on {device} with dtype {dtype}")
        start_time = time.time()
        
        try:
            self.pipe = FluxFillPipeline.from_pretrained(
                "black-forest-labs/FLUX.1-Fill-dev",
                torch_dtype=dtype
            )
            
            if not enable_cpu_offload:
                self.pipe = self.pipe.to(device)
            else:
                # CPU 오프로드로 VRAM 사용량 줄이기
                self.pipe.enable_model_cpu_offload()
                logger.info("Enabled model CPU offload for memory efficiency")
            
            if enable_memory_efficient_attention:
                try:
                    # xformers 또는 SDPA 사용
                    self.pipe.enable_xformers_memory_efficient_attention()
                    logger.info("Enabled xformers memory efficient attention")
                except Exception:
                    try:
                        self.pipe.enable_attention_slicing()
                        logger.info("Enabled attention slicing as fallback")
                    except Exception as e:
                        logger.warning(f"Could not enable memory efficient attention: {e}")
            
            load_time = time.time() - start_time
            logger.info(f"Pipeline loaded successfully in {load_time:.2f} seconds")
            
        except Exception as e:
            logger.error(f"Failed to load FLUX.1-Fill-dev pipeline: {e}")
            raise
    
    def generate(
        self,
        image: Union[Image.Image, str],
        mask_image: Union[Image.Image, str],
        prompt: str,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 30.0,
        max_sequence_length: int = 512,
        width: Optional[int] = None,
        height: Optional[int] = None
    ) -> Image.Image:
        """
        인페인트를 실행합니다.
        
        Args:
            image: 원본 이미지 (PIL Image 또는 파일 경로)
            mask_image: 마스크 이미지 (PIL Image 또는 파일 경로, 255=인페인트 영역)
            prompt: 생성할 객체에 대한 프롬프트
            negative_prompt: 네거티브 프롬프트 (옵션)
            seed: 랜덤 시드 (재현성을 위해)
            num_inference_steps: 추론 스텝 수
            guidance_scale: 가이던스 스케일 (높을수록 프롬프트 충실도 증가)
            max_sequence_length: 최대 시퀀스 길이
            width: 출력 이미지 가로 크기 (None이면 원본과 동일)
            height: 출력 이미지 세로 크기 (None이면 원본과 동일)
            
        Returns:
            생성된 이미지 (PIL Image)
        """
        # 이미지 로드
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            raise ValueError("image must be PIL Image or file path")
        
        if isinstance(mask_image, str):
            mask_image = Image.open(mask_image).convert("L")
        elif not isinstance(mask_image, Image.Image):
            raise ValueError("mask_image must be PIL Image or file path")
        
        # 크기 설정
        if width is None:
            width = image.width
        if height is None:
            height = image.height
        
        # 이미지 크기 조정 (필요한 경우)
        if image.size != (width, height):
            image = image.resize((width, height), Image.LANCZOS)
        if mask_image.size != (width, height):
            mask_image = mask_image.resize((width, height), Image.LANCZOS)
        
        # 시드 설정
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            logger.debug(f"Using seed: {seed}")
        
        # 프롬프트 전처리
        if negative_prompt is None:
            negative_prompt = "blurry, deformed, text, watermark, logo, low quality"
        
        logger.debug(f"Generating with prompt: '{prompt[:100]}...' (steps={num_inference_steps}, scale={guidance_scale})")
        
        start_time = time.time()
        
        try:
            # FLUX.1-Fill-dev 실행
            result = self.pipe(
                prompt=prompt,
                image=image,
                mask_image=mask_image,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                max_sequence_length=max_sequence_length,
                generator=generator
            )
            
            generation_time = time.time() - start_time
            logger.debug(f"Generation completed in {generation_time:.2f} seconds")
            
            return result.images[0]
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise
    
    def __del__(self):
        """리소스 정리"""
        if hasattr(self, 'pipe'):
            del self.pipe
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def create_context_aware_prompt(base_prompt: str, context: str = "railway track") -> str:
    """
    기본 프롬프트에 컨텍스트를 추가하여 더 나은 결과를 얻습니다.
    
    Args:
        base_prompt: 기본 객체 프롬프트
        context: 배경 컨텍스트
        
    Returns:
        향상된 프롬프트
    """
    # 기본 프롬프트가 이미 컨텍스트를 포함하고 있는지 확인
    if any(keyword in base_prompt.lower() for keyword in ["railway", "track", "rail", "train"]):
        enhanced_prompt = f"{base_prompt}, realistic, high detail, no text, no watermark"
    else:
        enhanced_prompt = f"A {base_prompt} on a {context}, realistic, high detail, no text, no watermark"
    
    return enhanced_prompt


def get_recommended_settings(image_size: tuple) -> dict:
    """
    이미지 크기에 따른 권장 설정을 반환합니다.
    
    Args:
        image_size: (width, height) 튜플
        
    Returns:
        권장 설정 딕셔너리
    """
    width, height = image_size
    total_pixels = width * height
    
    if total_pixels <= 512 * 512:
        # 작은 이미지
        return {
            "num_inference_steps": 30,
            "guidance_scale": 25.0,
            "max_sequence_length": 256
        }
    elif total_pixels <= 1024 * 1024:
        # 중간 이미지
        return {
            "num_inference_steps": 40,
            "guidance_scale": 30.0,
            "max_sequence_length": 512
        }
    else:
        # 큰 이미지
        return {
            "num_inference_steps": 50,
            "guidance_scale": 30.0,
            "max_sequence_length": 512
        }