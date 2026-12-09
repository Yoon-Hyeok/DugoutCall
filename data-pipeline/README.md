# 데이터 파이프라인

[Baseball Savant](https://baseballsavant.mlb.com) Statcast 원본(2023–2026)에서 `src/data/*.json`에 들어가는 모든 파생 데이터를 만들고, 앱에 쓰는 보정과 추천 규칙을 시간순 백테스트로 검증하는 스크립트입니다.
최근 시즌일수록 가중합니다 — `season_weighting.py`의 `SEASON_WEIGHTS = {2023: 0.25, 2024: 0.5, 2025: 0.75, 2026: 1.0}` (한 곳만 고치면 전체에 반영).

## 준비와 실행

```bash
pip install -r requirements.txt
cd data-pipeline
./run_all_pipeline.sh     # 01~24(23a 포함): 원본 다운로드 → CSV(../data) → 앱 데이터(../src/data/*.json)
./run_validation.sh       # 25~63: 검증·백테스트 (앱 데이터는 바꾸지 않음)
```

모든 스크립트는 이 폴더에서 실행하며, 같은 폴더에 생기는 중간 산출물(parquet, csv)을 서로 참조합니다.
`season_weighting.py`를 import 하는 스크립트가 `to_csv("파일명.csv")`로 저장하면 저장소의 `data/`에도 같은 파일이 자동으로 복사됩니다
(끄려면 `DUGOUT_NO_SYNC=1`, 다른 폴더로 보내려면 `DUGOUT_DATA_DIR=/경로`).

## 앱 데이터 만들기 (01~24)

| # | 스크립트 | 산출물 | 설명 |
|---|---|---|---|
| 01 | `01_download_multiseason.py` | `statcast_raw_20XX.parquet` | 시즌별 pitch-by-pitch 원본 다운로드(연도별 캐시) |
| 02 | `02_team_assignment_recent.py` | `player_teams.csv` | 가장 최근 경기의 팀 기준 소속 |
| 03 | `03_batter_splits_weighted.py` | `batter_splits_vs_hand_fixed.csv` | 타자의 상대 투수 손별 xwOBA |
| 04 | `04_pitcher_splits_weighted.py` | `pitcher_splits_vs_hand.csv` | 투수의 상대 타자 손별 허용 xwOBA |
| 05 | `05_train_model_weighted.py` | `batter_profiles2.csv`, `pitcher_profiles2.csv`, `pitcher_arsenal.csv`, `batter_pitchtype.csv`, `bvp_records.csv`, `park_factors.csv`, `pitcher_zone.csv`, `batter_zone.csv`, `model_params3.json` | 8개 피처 Ridge 학습, 선수 프로필, 구종·존 상성, 상대전적 |
| 06 | `06_defense_weighted.py` | `fielder_defense.csv` | 포지션별 수비 효율 |
| 07 | `07_catcher_throwing.py` | `catcher_cs.csv` | 포수 도루 저지율·팝타임 (Savant 리더보드, 시즌 가중) |
| 08 | `08_sprint_speed_weighted.py` | `sprint_speed.csv` | 스프린트 스피드 (대주자 추천) |
| 09 | `09_pitcher_roles_recency.py` | `pitcher_roles.csv` | 선발/마무리/중간계투 (최근성 가중, half-life 120일 — 46번, 마무리는 세이브 상황 등판 조건 추가 — 48번) |
| 10 | `10_pinch_hit_weighted.py` | `batter_pinchhit.csv` | 대타 전용 지표 (첫 타석이 4회 이후인 경기로 근사) |
| 11 | `11_pitch_count_fatigue_weighted.py` | `pitcher_pitchcount.csv` | 보직별 투구수 피로 (09번 이후 실행) |
| 12 | `12_pitcher_finisher.py` | `pitcher_finisher.csv` | 투수 결정구(2스트라이크 최다 구종) |
| 13 | `13_batting_order_slot.py` | `batter_lineup_slot.csv` | 타자별 최다 출전 타순과 상대 선발 투구손별 타순 |
| 14 | `14_batter_spray.py` | `batter_spray.csv` | 타자별 타구 방향 비율 (수비 보정 가중) |
| 15 | `15_pitch_mix_by_count.py` | `pitcher_count_mix.csv`, `pitcher_pitch_zone.csv` | 투수의 (타자 손 × 카운트 구간)별 구종 비율, 구종별 존 분포 |
| 15a | `15a_pitch_usage_by_season.py` | `pitcher_usage_season.csv` | 투수의 시즌별·상대 타석 좌/우별 구종 투구 수 (선수 서번트 탭에서 시즌을 골라 구종 비율을 보기 위한 용도) |
| 15b | `15b_pitch_locations.py` | `pitch_locations.csv` | 투수의 시즌·구종별 투구 위치(plate_x, plate_z) 표본 구종당 시즌 내 가장 최근 최대 120구 (선수 서번트 탭 투구 위치 히트맵) |
| 15c | `15c_pitch_movement.py` | `pitch_movement.csv`, `league_movement.csv` | 투수의 시즌·구종별 무브먼트(pfx_x, pfx_z 인치) 표본 구종당 시즌 내 가장 최근 최대 100구, 평균 구속, 팔 각도 중앙값 + 리그 평균 (선수 서번트 탭 무브먼트 그래프) |
| 15d | `15d_swing_locations.py` | `swing_locations.csv` | 타자의 시즌별 타격(공을 맞힌 스윙, 최근 150)·헛스윙(최근 60) 위치(plate_x, plate_z) 표본, 번트 제외 (선수 서번트 탭 타자 스윙 존 지도) |
| 15e | `15e_batted_balls.py` | `batted_balls.csv`, `barrel_zone.csv` | 타자의 시즌별 인플레이 타구 속도×발사각 표본(최근 250개, 배럴 여부 포함)과 배럴 영역 윤곽 (선수 서번트 탭 타자 타구 산점도) |
| 16 | `16_pitch_metrics.py` | `pitcher_pitch_metrics.csv`, `batter_pitch_metrics.csv`, `league_pitch_metrics.csv` | 구종별 헛스윙·땅볼·뜬공·삼진·기대 피해 (투구 추천) |
| 17 | `17_situation_values.py` | `situation_values.csv`, `league_constants.csv` | 주자·아웃 상태별 득점 가치(RE24) (앱에는 쓰이지 않음, 57·62번 검증용) |
| 18 | `18_player_status.py` | `player_status.csv` | MLB Stats API의 현역/은퇴 플래그. 은퇴 선수를 목록에서 제외 |
| 19 | `19_game_umpires.py` | `game_umpires.csv` | 경기별 주심 수집 (이어받기 가능) |
| 20 | `20_umpire_zones.py` | `umpire_zones.csv` | 주심별 존 경향(전체·좌·우·위·아래)과 표본 분할 안정성 검증, 시즌 평균 보정 |
| 21 | `21_bullpen_usage.py` | `rest_effects.csv` | 연투·최근 3일 투구량이 구원 투수 성적에 주는 영향 (불펜 가용성 툴팁) |
| 22 | `22_park_effect.py` | `park_delta.csv` | 구장 효과 = (실제 wOBA − xwOBA)의 구장별 평균을 n/(n+3000)로 수축 |
| 23 | `23_leverage_table.py` | `../src/data/leverage.json` | 상황 중요도(LI) 표. 타석 결과 확률로 승리확률 전이를 계산 (원자료 불필요) |
| 23a | `23a_savant_percentiles.py` | `savant_pct_{batter,pitcher}.csv`, `savant_val_{batter,pitcher}.csv` | Baseball Savant 시즌별 퍼센타일 순위와 지표별 실제 수치를 여러 리더보드에서 내려받음 (인터넷 필요, "선수 서번트" 탭용). 못 채운 지표는 그 칸만 비고 해당 리더보드의 열 이름을 출력함 |
| 23b | `23b_pitch_values.py` | `pitch_value.csv` | Savant "Pitch Arsenal Stats" 리더보드의 투수·구종별 RV/100·런 밸류·투구 수를 시즌별로 그대로 내려받음 (인터넷 필요). 부호는 Savant 그대로이며 실행 때 상·하위 투수를 출력해 확인 |
| 24 | `24_build_app_data.py` | `../src/data/*.json` | CSV → 앱 데이터 병합. `--verify`는 비교만, `--write`는 재생성 |

18·19·07번은 인터넷이 필요합니다(MLB Stats API / Savant). 18·19번 결과가 없으면 24번이 해당 항목을 건너뜁니다.

## 검증·백테스트 (25~63)

시간순 분할로 과거 구간에서 표와 계수를 만들고 최근 25% 경기(P3)에서 평가합니다. 공통 코드는 `backtest_common.py`입니다.
백테스트가 재는 것은 "예측이 실제 결과와 맞는가", "추천 신호가 실제 감독의 선택과 겹치는가"이며, 추천대로 했을 때 더 좋았는지는 반사실이라 검증할 수 없습니다.

| # | 스크립트 | 확인하는 것 |
|---|---|---|
| 25 | `25_model_leakage_check.py` | 선수 지표를 과거 구간으로만 계산해 모델 누수를 점검하고 방식별 성능·계수·보정 기울기 비교 (05번이 함수를 가져다 씀) |
| 26 | `26_risp_reliability.py` | 득점권 효과가 실력인지 운인지 경기 반분(split-half)으로 확인하고 수축 상수 추천 |
| 27 | `27_validate_tilt.py` | 투수가 타자 약점 구종 쪽으로 구종을 기울이는가 (holdout 로그손실로 β 추정) |
| 28 | `28_backtest_layers.py` | 보정 층(스플릿→회귀→구장→3회전→투구수→오늘 보정)이 실제 타석 wOBA를 더 잘 맞히는지 층별 비교 |
| 29 | `29_backtest_lineup.py` | 라인업 추천이 실제 선발 타순과 얼마나 가까운지, 스플릿 수축 K별 예측 정확도 |
| 30 | `30_backtest_pitching_change.py` | 투수 교체 검토 신호(상황 중요도·투구수·3회전·오늘 부진)가 실제 교체와 맞는지 |
| 31 | `31_backtest_variants.py` | 노이즈로 드러난 층(원본 스플릿·구장·투수별 3회전/투구수)의 대안 비교 |
| 32 | `32_backtest_substitutions.py` | 대타·대주자·대수비 추천 신호가 실제 교체를 짚는지(정밀도·재현율·AUC), LI·점수차·속도 문턱 격자 |
| 33 | `33_backtest_situational.py` | 암앵글·주자 효과·병살·시프트·수비 층이 미래 예측을 개선하는지 |
| 34 | `34_backtest_shift_defense.py` | 수비(타구 방향 가중 계수의 배율·상한)와 시프트를 PA 단위로 검증 |
| 35 | `35_backtest_final.py` | 확정한 구성을 합쳐 처음 구성과 비교(RMSE·보정 기울기·z), 예측 10분위 보정표 |
| 36 | `36_backtest_calibration.py` | 최종 예측의 사후 보정(선형·비대칭 수축·단조) 검증 |
| 37 | `37_backtest_park_handedness.py` | 구장 효과를 좌·우타로 나누면 더 정확한가 |
| 38 | `38_validate_leverage.py` | LI 표를 Statcast 승리확률 변화(`delta_home_win_exp`)로 단계별·상태별 검증 |
| 39 | `39_validate_pitch_advice.py` | 노릴 공/참을 공 지수: 구종 비율 예측, 타자·투수 지표 예측, 실제 스윙당 가치, 존별 타구 질 |
| 40 | `40_validate_today_mix.py` | 오늘 경기 구종 비율 기울임(TODAY_K) 검증 |
| 41 | `41_grid_pitching_change.py` | 투수 교체 검토 규칙의 상수 격자 (선발 결합식 가중, 검토 문턱) |
| 42 | `42_bullpen_signal.py` | 불펜 교체 신호 후보(새 이닝 등)와 앱 반영 규칙의 검토비율·정밀도·재현율 |
| 43 | `43_backtest_season_weights.py` | 시즌 가중치(균등·완만·가파름·최근 1시즌만)별 미래 타석 예측 정확도 비교 |
| 44 | `44_backtest_min_samples.py` | 최소 표본 기준(프로필 타석 80·120)별 미래 타석 예측 정확도 비교 |
| 45 | `45_backtest_split_shrink.py` | 매치업 예측에서 스플릿 수축 K(0~1200)와 최소 표본 컷오프를 앱과 같은 수축 방식으로 비교 |
| 46 | `46_backtest_role_halflife.py` | 투수 보직 판정 반감기(15~180일·감쇠 없음)별 이후 21일 실제 보직 적중도 비교 |
| 47 | `47_validate_reliever_pitchcount.py` | 마무리 17구·중간계투 20구 "투구수 많음" 기준을 실제 교체와 비교(구수 구간별 교체율, 기준별 정밀도·리프트·재현율) |
| 48 | `48_backtest_closer_rule.py` | 마무리 분류 규칙(현재 vs 세이브 상황 기반 후보)의 이후 21일 실제 마무리 역할 적중도 비교 |
| 49 | `49_backtest_ttop.py` | 3회전 페널티(0.0158 → 0.008) 검증: 회차별 잔차와 보정 크기 격자 | 
| 50 | `50_backtest_bvp.py` | 상대전적(BvP) 블렌딩 K=500 검증: 편차의 잔차 설명력(β)과 K 격자 | 
| 51 | `51_validate_pitch_reasons.py` | 투구 추천 근거 칩 ±5% 구간("평균과 비슷") 검증: 타자·투수 비율 구간별 실제 비율 | 
| 52 | `52_backtest_profile_shrink.py` | 프로필 값(타구속도·허용 타구속도 등) 표본 수축 효과: 수축 K 격자 × 재학습/적용만, 표본 크기별(적음·중간·많음) 비교 |
| 53 | `53_validate_pitch_by_type.py` | 투구 추천 지수의 구종 단위 검증: 공격(노릴 공 vs 참을 공 실제 스윙당 가치)·수비(던질 공 vs 피할 공 실제 투구당 기대 피해)를 구종별로, 지수 구간별 보정 기울기 |
| 54 | `54_experiment_type_shrink.py` | 53번에서 약했던 구종(기본 FC·KC)에만 수축 K 를 1·2·4·8·16배로 키워 공격 지수 기울기·수비 순위 차이가 나아지는지 비교 (53번을 한 번 통째로 돌림) |
| 55 | `55_validate_low_sample_flag.py` | "표본 적음"(스플릿 15타석) 기준 검증: 스플릿 타석 수 구간별로 원본 스플릿·선수 전체·앱 수축값의 예측 오차를 비교해 원본을 믿어도 되는 표본 크기를 찾음 |
| 56 | `56_validate_split_only_ranking.py` | 데이터 없는 선수(스플릿만 있는 경우)의 교체 순위가 실제 결과를 맞히는지 검증 |
| 57 | `57_validate_pitch_situational.py` | 투구 추천의 2스트라이크/풀카운트 파울 보정, 주자·아웃 상황 보정, 카운트 구간별 정확도 검증 |
| 58 | `58_validate_pitch_zone.py` | 코스(존) 추천 1순위가 실제 결과를 맞히는지 검증 (공격·수비, 타자 정보 없는 기준과 비교) |
| 59 | `59_experiment_zone_shrink.py` | 코스 순위 개선 실험: 타자 존 값을 리그 존 값 쪽으로 수축(K)하거나 리그 값만 쓰는 방식을 현재 방식과 비교 |
| 60 | `60_validate_zone_outside.py` | 수비 코스 추천에 존 밖(11~14)을 넣어도 되는지: 투구당 실제 득점가치(delta_run_exp)로 존 밖 포함 순위·존 안만 순위·가장 자주 던지는 존을 비교 |
| 61 | `61_validate_zone_runvalue.py` | 코스(존 안) 순위를 득점가치(delta_run_exp)로 재검증: 현재 앱(리그 존 값)·이전 앱·수축·가장 자주 던지는 존 비교 |
| 62 | `62_validate_situational_runvalue.py` | 57번 재검증: 파울 가치·주자/아웃 상황 보정을 실제 득점가치(delta_run_exp)로 평가해 보정과 무관한 지표로 효과 확인 |
| 63 | `63_check_app_pitch_advice.py` | 앱 코드(src/pitchAdvice.js)와 검증에 쓴 규칙이 같은 결과를 내는지 확인: 파이썬 독립 구현과 node의 recommend()를 무작위 조합 수천 개로 비교 (원본 데이터 불필요, node 필요) |

결과와 결론은 [`../docs/METHODOLOGY.md`](../docs/METHODOLOGY.md)에 정리되어 있습니다.

## 참고

- 리그 평균 xwOBA, 병살 유도율 등은 데이터에서 동적으로 계산하며 하드코딩된 값이 없습니다.
- 최소 표본 기준(`MIN_BATTER_PA=40`, `MIN_PITCHER_PA=60` 등, 44번 백테스트 근거)은 다시즌 가중 합산 기준입니다.
- 시즌 원본(수백만 행 parquet)은 `.gitignore`로 저장소에서 제외됩니다.
- 28~37번처럼 서로 불러 쓰는 스크립트는 `importlib.import_module("28_backtest_layers")` 식으로 숫자로 시작하는 모듈명을 씁니다. 번호를 바꾸면 이 호출도 같이 바꿔야 합니다.
- 상황 중요도 기준 백테스트(30·32번)는 `leverage_table.py`를 통해 앱과 같은 LI 표(`src/data/leverage.json`)를 씁니다. 먼저 23번을 실행하세요. `LEV_MODE=old` 환경변수로 예전 합산 점수 기준 결과도 볼 수 있습니다.
- 앱에서 쓰지 않는 값(득점권·병살·시프트·선수별 구장 기록 등)은 백테스트에서 효과가 없어 앱 데이터에서 제외했습니다. 근거는 METHODOLOGY의 "폐기한 보정"에 있습니다.
