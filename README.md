# Assignment 3 – 3D Motion Data Post-Processing

RED RED 챌린지 쇼츠 5개에서 MediaPipe 3D 키포인트를 추출하고, 제공된 높이 보정에 후처리 단계를 추가해 품질을 개선했다.

## 코드
| 파일 | 내용 |
|---|---|
| `scripts/p1_create_raw_keypoints.py` | 영상 다운로드 + MediaPipe 3D 키포인트 추출 (제공 코드, 수정 없음) |
| `scripts/p1_2_post_processing.py` | **수정본.** 제공된 높이 보정 앞에 좌우 보정 → 글리치 제거 → PCHIP 보간 → Butterworth 6Hz → 뼈 길이 고정 추가 |
| `scripts/p1_4_experiments.py` | 보고서의 모든 실험 수치 재현 (`results/motion/*.csv`) |
| `scripts/p1_5_figures.py` | 보고서 그래프 생성 (`results/motion/*.png`) |
| `scripts/p1_6_view_motion.py` | Viser로 베이스라인(주황) vs 보정 후(초록) 동시 재생 |
| `unity_scripts/FootGrounder.cs` | Unity 시각화용: 캐릭터 발을 바닥에 맞추고 발 방향을 평평하게 고정 |

## 실행 순서 (final_project 폴더에서)
```bash
conda activate ai_ml
python scripts/p1_create_raw_keypoints.py
python scripts/p1_2_post_processing.py
python scripts/p1_4_experiments.py
python scripts/p1_5_figures.py
python scripts/p1_6_view_motion.py 류진 --start 16.8 --end 17.4 --speed 0.25
```
`p1_2_post_processing.py` 결과는 `data/processed/`에 저장된다: `_provided`(베이스라인), `_refined`(보정 후), 60fps 영상은 `_30fps.csv`도 함께 저장.

## Unity
BlazePose 씬에서 `World`의 Source Actor에 캐릭터를 넣고 `_provided_30fps.csv` / `_refined_30fps.csv`를 각각 재생. 캐릭터에 `FootGrounder` 컴포넌트를 추가.

## 데이터
`data/raw_keypoints/`에 춤 영상 5개의 키포인트(npz)만 포함. 원본 영상은 저작권 문제로 올리지 않음.
