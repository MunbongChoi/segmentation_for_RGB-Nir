# 4-Channel SpaceNet Instance Segmentation

PyTorch/torchvision 기반 4채널 TIF instance segmentation 파이프라인입니다. 기본 모델은 Mask R-CNN이며, SpaceNet 2/4/6의 건물 footprint 라벨(GeoJSON 또는 CSV WKT)을 instance mask로 변환해 학습합니다.

## 핵심 전제

- 입력 영상: TIF
- 기본 태스크: building instance segmentation
- 사용 데이터: SpaceNet 2, SpaceNet 4, SpaceNet 6
- SpaceNet 6 입력: PS-RGBN 사용
- SpaceNet PS-RGBN 밴드 순서: `B,G,R,N`
- 모델 입력 순서: `R,G,B,N`

`configs/default.yaml`은 원본 TIF의 `B,G,R,N`을 모델 입력 `R,G,B,N`으로 읽도록 설정되어 있습니다.

```yaml
data:
  channel_indices: [2, 1, 0, 3]
```

이는 zero-based index입니다. 원본 밴드가 `B=0, G=1, R=2, N=3`일 때 `R,G,B,N` 순서로 로딩합니다. ImageNet pretrained backbone의 첫 3채널 의미를 맞추기 위한 설정입니다.

## 설치

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e .
```

CUDA 환경이면 PyTorch는 사용 중인 CUDA 버전에 맞춰 별도 설치하는 것이 안전합니다.

Windows conda 환경에서 `libiomp5md.dll already initialized` 오류가 나면 PyTorch/GDAL/NumPy 계열 패키지가 서로 다른 채널에서 섞였을 가능성이 큽니다. 새 가상환경에서 PyTorch와 geospatial 의존성을 일관된 채널로 다시 설치하는 방식을 권장합니다.

## 데이터 Manifest

학습은 CSV manifest를 기준으로 동작합니다.

```csv
image_path,label_path,split,dataset
C:/data/SN2/image_001.tif,C:/data/SN2/label_001.geojson,train,spacenet2
C:/data/SN4/image_002.tif,C:/data/SN4/label_002.geojson,val,spacenet4
C:/data/SN6/ps_rgbn_003.tif,C:/data/SN6/label_003.geojson,train,spacenet6
```

자동 매칭 보조 스크립트:

```powershell
python scripts/prepare_manifest.py `
  --image-dir C:/data/SN6/PS-RGBN `
  --label-dir C:/data/SN6/labels `
  --dataset spacenet6 `
  --output data/manifest.csv
```

SpaceNet 배포 구조는 버전과 tarball에 따라 파일명이 다를 수 있습니다. 자동 매칭이 실패하면 manifest CSV를 직접 수정하는 방식이 가장 확실합니다.

## 학습

```powershell
python -m rgbnir_seg.train --config configs/default.yaml
```

결과는 `output_dir` 아래에 저장됩니다.

- `checkpoints/best.pt`: validation loss가 가장 낮은 checkpoint
- `checkpoints/last.pt`: 마지막 epoch checkpoint
- `history.json`: epoch별 train/validation loss

## 평가 및 CSV 저장

```powershell
python -m rgbnir_seg.eval `
  --config configs/default.yaml `
  --checkpoint runs/spacenet_rgbnir_maskrcnn/checkpoints/best.pt `
  --split val `
  --output-dir runs/eval
```

저장 파일:

- `runs/eval/val_per_image_metrics.csv`: 이미지별 IoU, Dice, IoU50 precision/recall/F1
- `runs/eval/val_summary_metrics.csv`: 전체 평균 IoU, Dice, AP50, mAP50-95

현재 저장되는 주요 컬럼:

- `semantic_iou`, `semantic_dice`: 이미지 단위 binary building mask 기준 IoU/Dice
- `mean_matched_iou50`, `mean_matched_dice50`: IoU 0.5 이상으로 매칭된 instance 평균
- `ap_50`: IoU 0.5 기준 AP
- `map_50_95`: IoU 0.50부터 0.95까지 0.05 간격 AP 평균

## 추론

```powershell
python -m rgbnir_seg.predict `
  --config configs/default.yaml `
  --checkpoint runs/spacenet_rgbnir_maskrcnn/checkpoints/best.pt `
  --input C:/data/test_tifs `
  --output-dir runs/predictions
```

각 입력 TIF마다 예측 polygon GeoJSON이 생성됩니다.
