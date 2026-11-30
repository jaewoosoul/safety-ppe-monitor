# 라벨 통계 (참고용, 현재 학습에 쓰지 않음)

초기 검토 때 라벨 86,914개에서 2만 장을 뽑아 만든 통계. 지금 쓰는 데이터는 [data.md](data.md) 참고.

## 처리 결과

- box_too_small: 18
- images_test: 2,000
- images_train: 14,000
- images_val: 4,000
- json_total: 86,914
- no_target_class: 18

## 클래스별 박스 수

| id | class | train | val | test |
|---|---|---|---|---|
| 0 | helmet | 24,141 | 6,963 | 3,399 |
| 1 | no_helmet | 13,519 | 3,774 | 1,995 |
| 2 | belt | 33,161 | 9,518 | 4,767 |
| 3 | no_belt | 6,167 | 1,756 | 849 |
| 4 | hook | 7,902 | 2,307 | 1,128 |
| 5 | no_hook | 6,977 | 1,966 | 1,032 |
