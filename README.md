# safety-ppe-monitor

건설·공공시설 현장 CCTV 영상에서 **안전모, 안전벨트, 안전고리 착용 여부**를 실시간으로 감지하고 관리자에게 알리는 시스템.

## 데이터

- 출처: AI Hub「공사현장 안전장비 인식 이미지」(내국인 신청, 원본 재배포 금지 가정 → 저장소에는 변환 스크립트만 포함)
- 사용 범위: `4.공항시설 > 인천공항 제2여객터미널 증축공사(서측) > 1.안전보호구만` (라벨 86,914장 중 2만 장 샘플링)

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
python scripts/aihub_to_yolo.py \
  --labels ./aihub/labels/4.공항시설 \
  --images ./aihub/images/4.공항시설 \
  --out ./dataset --folder-filter 안전보호구만 --max-images 20000
```

`--images`를 빼면 라벨과 `file_list.txt`(필요한 이미지 목록), `STATS.md`(클래스 통계)만 만든다.
미착용 등 희귀 클래스가 들어있는 이미지를 우선 샘플링하고 7:2:1로 분할한다.

## 학습

`notebooks/01_train_colab.ipynb` 참고 (Ultralytics YOLO, Colab T4).

## 라이선스 메모

Ultralytics YOLO는 AGPL-3.0. 이 저장소는 전체 공개로 운영한다. 실제 기관 도입 시 엔터프라이즈 라이선스 검토 필요.
