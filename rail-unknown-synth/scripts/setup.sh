#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt

# 비대화식 HF 로그인
if [[ -n "${HF_TOKEN:-}" ]]; then
	python - <<PY
import os
from huggingface_hub import login
login(token=os.environ["HF_TOKEN"], add_to_git_credential=True)
print("HuggingFace login OK")
PY
else
	echo "HF_TOKEN이 설정되지 않았습니다. gated 모델 접근 전 토큰을 환경변수로 설정하세요."
fi
