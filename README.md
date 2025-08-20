# YOLO Unknown Synth Dataset Generator

철로 배경 이미지에 FLUX.1-Fill-dev 인페인팅을 사용하여 "unknown" 물체를 합성하고, YOLO 객체 검출 데이터셋을 자동 생성하는 도구입니다.

## 🎯 프로젝트 목표

- **철로 배경 이미지** 위 **ROI(Region of Interest) 내부**에 **원형 마스크**를 생성
- **FLUX.1-Fill-dev** 모델을 사용하여 해당 영역에 **정체불명 물체** 인페인팅
- 생성된 물체를 **YOLO 형식 라벨**로 자동 기록하여 학습 데이터셋 구축
- **단일 클래스 "unknown"** 객체 검출 모델 학습용 데이터 생성

## ✨ 주요 기능

### 🔧 핵심 기능
- **거리변환 기반 원 배치**: ROI 마스크 내에서 안전한 원 위치 자동 계산
- **FLUX.1-Fill-dev 인페인팅**: 최신 diffusion 모델을 활용한 고품질 객체 생성
- **자동 YOLO 라벨링**: 생성된 객체를 YOLO 형식으로 자동 라벨링
- **품질 필터링**: 블러, 노이즈, 노출 등을 자동 검사하여 저품질 이미지 제외
- **배치 처리**: 대량의 이미지를 효율적으로 처리

### ⚙️ 설정 가능한 옵션
- 원 크기: 이미지 가로폭의 4%~10% (조정 가능)
- 원 개수: 이미지당 1~2개 (조정 가능)
- 6,000개 물체 프롬프트 순환 사용
- 훈련/검증 데이터 자동 분할 (기본 9:1)

## 🏗️ 프로젝트 구조

```
yolo-unknown-synth/
├── README.md
├── LICENSE
├── requirements.txt
├── data.yaml                    # YOLO 학습용 설정
├── configs/
│   └── synth.yaml              # 파이프라인 설정
├── data/
│   ├── backgrounds/            # 철로 원본 이미지
│   ├── roi_masks/             # ROI 마스크 (255=레일 내부)
│   ├── prompts.txt            # 6000개 물체 프롬프트
│   └── yolo/                  # 출력 데이터셋
│       ├── images/{train,val}
│       └── labels/{train,val}
├── src/
│   ├── synth/
│   │   ├── mask_sampler.py    # ROI 내부 원 배치
│   │   ├── flux_fill.py       # FLUX.1-Fill-dev 래퍼
│   │   ├── yolo_writer.py     # YOLO 라벨 저장
│   │   └── pipeline.py        # 엔드투엔드 파이프라인
│   ├── quality/
│   │   └── filters.py         # 품질 필터
│   └── utils/
│       └── io.py              # 입출력 유틸리티
├── scripts/
│   ├── setup.sh               # 환경 설정
│   ├── gen_dataset.sh         # 데이터셋 생성
│   └── train_yolo.sh          # YOLO 학습
└── tests/                     # 단위 테스트
```

## 🚀 빠른 시작

### 방법 1: Docker 사용 (권장)

```bash
# 레포지토리 클론
git clone <repository-url>
cd yolo-unknown-synth

# Docker 환경 전체 설정
./scripts/docker-setup.sh setup

# 컨테이너에 접속
./scripts/docker-setup.sh shell
```

### 방법 2: 로컬 환경 설정

```bash
# 레포지토리 클론
git clone <repository-url>
cd yolo-unknown-synth

# 환경 설정 및 의존성 설치
./scripts/setup.sh
```

### 2. 데이터 준비

#### 필수 데이터
- `data/backgrounds/`: 철로 배경 이미지들 (.jpg, .png 등)
- `data/roi_masks/`: 동일한 해상도의 ROI 마스크들 (255=레일 내부, 0=외부) **[선택사항]**
- `data/prompts.txt`: 물체 프롬프트 목록 (한 줄에 하나씩, 6000개 권장)

**참고**: ROI 마스크가 없어도 자동으로 사다리꼴 형태의 철로 ROI를 생성합니다!

#### 데이터 구조 예시
```
data/
├── backgrounds/
│   ├── railway_001.jpg
│   ├── railway_002.jpg
│   └── ...
├── roi_masks/
│   ├── railway_001.png    # 동일한 파일명
│   ├── railway_002.png
│   └── ...
└── prompts.txt
```

### 3. 데이터셋 생성

```bash
# 기본 설정으로 데이터셋 생성
./scripts/gen_dataset.sh

# 고급 옵션
./scripts/gen_dataset.sh \
    --config configs/synth.yaml \
    --background_dir data/backgrounds \
    --roi_mask_dir data/roi_masks \
    --output_root data/yolo \
    --train_val_split 0.9 \
    --max_images 1000
```

### 4. ROI 마스크 생성 (선택사항)

ROI 마스크가 없다면 사다리꼴 형태로 자동 생성할 수 있습니다:

```bash
# 기본 프리셋으로 ROI 마스크 생성
python scripts/create_roi_masks.py -i data/backgrounds -o data/roi_masks --preset default --visualize

# 사용자 정의 파라미터로 생성
python scripts/create_roi_masks.py -i data/backgrounds -o data/roi_masks \
    --bottom_x1_ratio 0.25 --bottom_x2_ratio 0.7 \
    --top_x1_ratio 0.42 --top_x2_ratio 0.58 \
    --top_y_ratio 0.65 --visualize

# 사용 가능한 프리셋 확인
python scripts/create_roi_masks.py --help-presets
```

### 5. YOLO 모델 학습

```bash
# 기본 설정으로 학습
./scripts/train_yolo.sh

# 고급 옵션
./scripts/train_yolo.sh \
    --model yolo11s.pt \
    --epochs 100 \
    --batch 16 \
    --imgsz 1280
```

## ⚙️ 설정

### 파이프라인 설정 (`configs/synth.yaml`)

```yaml
# 디바이스 설정
device: "cuda"
dtype: "bfloat16"

# ROI 생성 설정 (ROI 마스크가 없을 때 자동 생성)
roi_params:
  bottom_x1_ratio: 0.3    # 하단 좌측 x 비율
  bottom_x2_ratio: 0.65   # 하단 우측 x 비율
  top_x1_ratio: 0.45      # 상단 좌측 x 비율
  top_x2_ratio: 0.55      # 상단 우측 x 비율
  top_y_ratio: 0.6        # 상단 y 비율

# 원 생성 설정
min_circles: 1
max_circles: 2
diameter_min_ratio: 0.04  # 이미지 가로폭의 4%
diameter_max_ratio: 0.10  # 이미지 가로폭의 10%

# FLUX.1-Fill-dev 설정
num_inference_steps: 50
guidance_scale: 30.0
max_sequence_length: 512

# 품질 필터 설정
enable_quality_filter: true
min_laplacian_var: 100.0
max_noise_ratio: 0.3
```

### 프롬프트 파일 (`data/prompts.txt`)

```
cardboard box
plastic container
metal barrel
wooden crate
tire
traffic cone
construction barrier
# ... 6000개 프롬프트
```

## 🔧 고급 사용법

### Python API 사용

```python
from src.synth import SynthDatasetPipeline
import yaml

# 설정 로드
with open('configs/synth.yaml', 'r') as f:
    config = yaml.safe_load(f)

# 파이프라인 생성 및 실행
pipeline = SynthDatasetPipeline(config)
pipeline.generate_dataset(
    background_dir='data/backgrounds',
    roi_mask_dir='data/roi_masks',
    output_root='data/yolo',
    train_val_split=0.9
)
```

### 개별 모듈 사용

```python
from src.synth import CircleSampler, FluxFiller, YOLOLabelWriter
from PIL import Image
import numpy as np

# ROI 내 원 배치
sampler = CircleSampler()
circles = sampler.sample_circles_in_roi(
    roi_mask, width, height, n_circles=2
)

# FLUX 인페인팅
filler = FluxFiller()
result = filler.generate(
    image=background,
    mask_image=circle_mask,
    prompt="mysterious object"
)

# YOLO 라벨 저장
writer = YOLOLabelWriter()
writer.write_yolo_labels(
    "output.txt", circles, width, height
)
```

## 🐳 Docker 사용법

### Docker 환경 설정

```bash
# 전체 설정 (이미지 빌드 + 컨테이너 시작)
./scripts/docker-setup.sh setup

# 컨테이너에 접속
./scripts/docker-setup.sh shell

# 컨테이너 상태 확인
./scripts/docker-setup.sh status
```

### Docker 서비스들

```bash
# Jupyter Lab 시작 (http://localhost:8889)
./scripts/docker-setup.sh jupyter

# TensorBoard 시작 (http://localhost:6007)  
./scripts/docker-setup.sh tensorboard

# 로그 확인
./scripts/docker-setup.sh logs

# 컨테이너 재시작
./scripts/docker-setup.sh restart

# 정리
./scripts/docker-setup.sh clean
```

### Docker Compose 직접 사용

```bash
# 기본 서비스 시작
docker-compose up -d yolo-synth

# Jupyter Lab 포함 시작
docker-compose --profile jupyter up -d

# 전체 서비스 시작
docker-compose --profile jupyter --profile tensorboard up -d
```

## 🧪 테스트

```bash
# 단위 테스트 실행
python -m pytest tests/ -v

# 특정 모듈 테스트
python -m pytest tests/test_mask_sampler.py -v

# Docker 환경에서 테스트
./scripts/docker-setup.sh shell
python -m pytest tests/ -v
```

## 📊 품질 관리

### 자동 품질 필터
- **블러 검출**: 라플라시안 분산 기반
- **노이즈 평가**: 고주파 성분 분석
- **노출 검사**: 히스토그램 기반 과노출/저노출 검출
- **대비 평가**: 표준편차 기반 대비 측정

### 통계 및 메타데이터
- 생성 과정의 모든 정보를 `metadata.jsonl`에 기록
- 프롬프트 사용 분포, 생성 시간, 품질 점수 등 추적
- 실패 원인 분석 및 디버깅 정보 제공

## 🚨 중요 사항 및 제한

### FLUX.1-Fill-dev 라이선스
⚠️ **중요**: `FLUX.1-Fill-dev`는 **비상업용 라이선스**입니다.
- 모델 자체의 상업적 사용은 제한됨
- 생성된 이미지의 사용은 허용 범위 내
- 상업적 사용 계획이 있다면 [상업 라이선스](https://bfl.ai) 구입 필요

### 시스템 요구사항

#### Docker 환경 (권장)
- **Docker**: 20.10 이상
- **NVIDIA Container Toolkit**: GPU 지원용
- **CUDA**: 12.9 지원 GPU
- **GPU 메모리**: 16GB 이상 권장
- **저장공간**: 생성할 데이터셋 크기에 따라

#### 로컬 환경
- **Python**: 3.10 이상
- **CUDA**: 12.9 이상
- **GPU 메모리**: 16GB 이상 권장 (BF16/FP16 사용)
- **저장공간**: 생성할 데이터셋 크기에 따라

### 성능 최적화
- `bfloat16` 사용으로 메모리 사용량 절약
- `xformers` 또는 SDPA로 어텐션 최적화
- CPU 오프로드 옵션으로 VRAM 부족 시 대응

## 🐛 문제 해결

### 일반적인 문제들

**Q: "No circles could be placed" 오류가 발생합니다.**
A: ROI 마스크가 너무 작거나, 원의 크기가 너무 큽니다. `diameter_max_ratio`를 줄이거나 ROI 영역을 확대해보세요.

**Q: CUDA 메모리 부족 오류가 발생합니다.**
A: `configs/synth.yaml`에서 `enable_cpu_offload: true`로 설정하거나, `batch_size`를 줄여보세요.

**Q: 생성 속도가 너무 느립니다.**
A: `num_inference_steps`를 줄이거나, 더 작은 이미지 크기를 사용해보세요.

**Q: 품질 필터가 너무 많은 이미지를 제외합니다.**
A: `configs/synth.yaml`에서 품질 필터 임계값을 조정하거나 `enable_quality_filter: false`로 비활성화하세요.

## 📈 성능 벤치마크

### 생성 속도 (RTX 4090 기준)
- **1280x960 이미지**: ~15-20초/장
- **640x480 이미지**: ~8-12초/장
- **배치 처리**: 1000장 기준 약 4-6시간

### 품질 지표
- **성공률**: ~85-95% (품질 필터 적용 시)
- **YOLO mAP**: 실제 데이터에 따라 상이

## 🤝 기여하기

1. 이슈 리포트: 버그 발견 시 GitHub Issues에 상세히 기록
2. 기능 제안: 새로운 기능 아이디어 공유
3. 코드 기여: Pull Request 환영
4. 문서 개선: README, 주석 등 문서 품질 향상

## 📄 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.

**단, FLUX.1-Fill-dev 모델은 별도의 라이선스를 가지므로 주의하세요.**

## 🙏 감사의 말

- [Black Forest Labs](https://bfl.ai)의 FLUX.1-Fill-dev 모델
- [Hugging Face](https://huggingface.co)의 Diffusers 라이브러리
- [Ultralytics](https://ultralytics.com)의 YOLO 구현

## 📞 지원 및 연락

- GitHub Issues: 버그 리포트 및 기능 요청
- 이메일: [프로젝트 관리자 이메일]
- 문서: [추가 문서 링크]

---

**Happy Coding! 🚂✨**# inpaint_obstacle_on_railway
