# safety-ppe-monitor

건설·공공시설 현장 CCTV 영상에서 **안전모, 안전벨트, 안전고리 착용 여부**를 실시간으로 감지하고 관리자에게 알리는 시스템.

## 데이터

- 출처: AI Hub「공사현장 안전장비 인식 이미지」(내국인 신청, 원본 재배포 금지 가정 → 저장소에는 변환 스크립트만 포함)
- 사용 범위: Validation `4.공항시설` (인천공항 제2여객터미널 증축공사 동측·서측), 사진 4,010장. 자세한 내용은 [docs/data.md](docs/data.md)

| id | class | AI Hub 원본 |
|---|---|---|
| 0 | helmet | 07 안전모 착용 |
| 1 | no_helmet | 08 안전모 미착용 |
| 2 | belt | 01 안전벨트 착용 |
| 3 | no_belt | 02 안전벨트 미착용 |
| 4 | hook | 03 안전고리 결착 |
| 5 | no_hook | 04 안전고리 미결착 |

안전화(05/06)는 CCTV에서 작게 잡혀 2차 목표(`--with-shoes`).

## 변환

```bash
python scripts/aihub_to_yolo.py --labels data/raw/labels --images data/raw/images --out dataset
```

동측 사진 전체를 test로 떼고, 서측을 비슷한 화면끼리 묶어 train/val로 나눈다.
사진 없이 라벨 통계만 볼 때는 `--images`를 빼고 `--split-mode random`을 쓴다.

## 학습

`scripts/pack_for_colab.py`로 `dataset_960.zip`을 만든 뒤 `notebooks/01_train_colab.ipynb`를 따른다 (Ultralytics YOLO, Colab GPU).

## 라이선스 메모

Ultralytics YOLO는 AGPL-3.0. 이 저장소는 전체 공개로 운영한다. 실제 기관 도입 시 엔터프라이즈 라이선스 검토 필요.
