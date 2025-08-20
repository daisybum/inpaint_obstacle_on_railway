from __future__ import annotations
from typing import List
import random


class PromptCycler:
	def __init__(self, prompts: List[str]):
		if not prompts:
			raise ValueError("prompts list is empty")
		self._prompts = prompts
		self._n = len(prompts)
		self._idx = 0

	def next(self, k: int) -> List[str]:
		if k <= 0:
			return []
		result: List[str] = []
		for _ in range(k):
			result.append(self._prompts[self._idx])
			self._idx = (self._idx + 1) % self._n
		return result


def load_prompts(path: str) -> List[str]:
	with open(path, "r", encoding="utf-8") as f:
		prompts = [line.strip() for line in f if line.strip()]
	if not prompts:
		raise ValueError("prompts file is empty")
	return prompts


def sample_prompts(prompts: List[str], k: int, rng: random.Random) -> List[str]:
	return [rng.choice(prompts) for _ in range(k)]
