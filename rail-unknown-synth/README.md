# rail-unknown-synth

YOLO 학습용 철로 배경 이미지에 "unknown" 물체를 인페인트로 합성하는 데이터셋 생성 레포지터리.

- 인페인트 모델: `black-forest-labs/FLUX.1-Fill-dev`
- 합성 규칙:
  - ROI 내부에 투명한 원(가로 폭의 1/10 ~ 1/25)을 1~2개 배치
  - 각 원 내부를 프롬프트로 인페인트하여 "unknown" 객체 생성
  - YOLO 라벨은 원의 외접 박스를 사용 (class: `unknown`)

## 사전 준비
1) Hugging Face 토큰 (gated 모델 접근): 환경변수 `HF_TOKEN` 설정
2) 배경 이미지 및 ROI 마스크 배치
   - `data/backgrounds/*.jpg|png`
   - `data/roi_masks/*.png` (배경과 동일 파일명, 흰색=ROI)
3) 6,000개 프롬프트 파일: `data/prompts.txt` (한 줄당 하나)

## 설치
```bash
pip install -r requirements.txt
```

## 데이터 생성
```bash
# (옵션 1) 환경변수로 HF 토큰 설정 후 실행
HF_TOKEN=hf_xxx python main.py \
  --background_dir data/backgrounds \
  --roi_mask_dir data/roi_masks \
  --output_root data/yolo \
  --train_val_split 0.9 \
  --max_images 0 \
  --steps 30 \
  --guidance 30 \
  --seed 42

# (옵션 2) 설정 파일로 HF 토큰 주입 (configs/synth.yaml의 hf_token 사용)
python main.py \
  --config configs/synth.yaml \
  --background_dir data/backgrounds \
  --roi_mask_dir data/roi_masks \
  --output_root data/yolo \
  --train_val_split 0.9 \
  --max_images 0 \
  --steps 30 \
  --guidance 30 \
  --seed 42
```

생성 결과:
- `data/yolo/images/{train,val}/*.jpg`
- `data/yolo/labels/{train,val}/*.txt`
- `data/yolo/data.yaml`

## 학습(예: Ultralytics YOLO)
```bash
pip install ultralytics
yolo detect train data=data/yolo/data.yaml model=yolov8n.pt imgsz=1024 epochs=50 batch=8
```

## 라이선스
- 모델은 FLUX.1 dev 라이선스 조건을 따릅니다. 상업적 이용 전에 조건을 반드시 확인하세요.

## 보안 주의
- `configs/synth.yaml`의 `hf_token`은 민감정보입니다. 공개 저장소에 커밋하지 마세요.
