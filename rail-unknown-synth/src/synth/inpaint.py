from __future__ import annotations
import os
from typing import Optional
import torch
import numpy as np
import cv2
from PIL import Image



class FluxFillWrapper:
	def __init__(self, steps: int = 30, guidance: float = 30.0, dtype_override: Optional[str] = None, model_id: Optional[str] = "black-forest-labs/FLUX.1-Fill-dev"):
		self.steps = steps
		self.guidance = guidance

		self._use_fallback = False
		self.pipe = None

		device = "cuda" if torch.cuda.is_available() else "cpu"
		# dtype 결정: 명시적 요청 우선
		if dtype_override:
			if dtype_override == "fp16":
				dtype = torch.float16
			elif dtype_override == "bf16":
				dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
			else:  # fp32
				dtype = torch.float32
		else:
			if device == "cuda":
				# 기본: CUDA에서는 bf16 지원 시 bf16, 아니면 fp16로 VRAM 절약
				dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
			else:
				# CPU에서는 fp32
				dtype = torch.float32
		token = os.environ.get("HF_TOKEN")

		try:
			# 모델에 따라 적절한 파이프라인을 선택해 로드
			kwargs = {"torch_dtype": dtype}
			if token:
				kwargs["token"] = token
			pipe = None
			if model_id and ("flux" in model_id.lower()):
				from diffusers import FluxFillPipeline
				try:
					pipe = FluxFillPipeline.from_pretrained(model_id, **kwargs)
				except TypeError:
					if token:
						kwargs.pop("token")
						kwargs["use_auth_token"] = token
					pipe = FluxFillPipeline.from_pretrained(model_id, **kwargs)
			else:
				from diffusers import AutoPipelineForInpainting
				try:
					pipe = AutoPipelineForInpainting.from_pretrained(model_id, **kwargs)
				except TypeError:
					if token:
						kwargs.pop("token")
						kwargs["use_auth_token"] = token
					pipe = AutoPipelineForInpainting.from_pretrained(model_id, **kwargs)

			self.pipe = pipe
			self.pipe.to(device)
			# 메모리 최적화 옵션
			try:
				self.pipe.enable_vae_slicing()
				self.pipe.enable_vae_tiling()
			except Exception:
				pass
		except Exception as e:
			# CUDA/라이브러리 미탑재 등으로 diffusers 파이프라인 로드 실패 → CPU 안전 Fallback 사용
			print(f"[WARN] 파이프라인 로드 실패, 간이 CPU Fallback 사용: {e}")
			self._use_fallback = True

	def inpaint(self, image: Image.Image, mask: Image.Image, prompt: str, seed: Optional[int] = None) -> Image.Image:
		if not self._use_fallback and self.pipe is not None:
			generator = None
			if seed is not None:
				generator = torch.Generator(device=self.pipe.device).manual_seed(int(seed))
			# 일부 파이프라인(FUX)은 max_sequence_length를 받지만, SD/SDXL 계열은 받지 않음.
			try:
				res = self.pipe(
					prompt=prompt,
					image=image,
					mask_image=mask,
					num_inference_steps=self.steps,
					guidance_scale=self.guidance,
					max_sequence_length=512,
					generator=generator,
				).images[0]
			except TypeError:
				res = self.pipe(
					prompt=prompt,
					image=image,
					mask_image=mask,
					num_inference_steps=self.steps,
					guidance_scale=self.guidance,
					generator=generator,
				).images[0]
			return res

		# CPU Fallback: 마스크 영역을 랜덤 텍스처로 채우고 가장자리 블렌딩
		np_img = np.array(image.convert("RGB"))
		np_mask = np.array(mask.convert("L"))
		if seed is not None:
			rng = np.random.default_rng(int(seed))
			random_tex = rng.integers(0, 256, size=np_img.shape, dtype=np.uint8)
		else:
			random_tex = np.random.randint(0, 256, size=np_img.shape, dtype=np.uint8)
		out = np_img.copy()
		m = np_mask > 0
		out[m] = random_tex[m]
		# 경계 부드럽게: 마스크 가장자리 블러를 알파로 사용
		blur_mask = cv2.GaussianBlur(np_mask, (0, 0), sigmaX=3, sigmaY=3)
		alpha = (blur_mask.astype(np.float32) / 255.0)[..., None]
		blended = (alpha * out.astype(np.float32) + (1 - alpha) * np_img.astype(np.float32)).astype(np.uint8)
		return Image.fromarray(blended, mode="RGB")
