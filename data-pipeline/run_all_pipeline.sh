#!/bin/bash
# 앱 데이터 전체 재생성: Statcast 원본 → 중간 CSV(../data) → ../src/data/*.json
#
#   cd data-pipeline && chmod +x run_all_pipeline.sh && ./run_all_pipeline.sh
#
# 검증·백테스트(25~63번)는 앱 데이터를 만들지 않으므로 run_validation.sh 로 따로 돌립니다.
# 중간에 하나라도 실패하면(set -e) 그 자리에서 멈춥니다. 해당 단계만 다시 실행하면 됩니다.

set -e

if [ -f statcast_raw_2023.parquet ] && [ -f statcast_raw_2024.parquet ] && [ -f statcast_raw_2025.parquet ] && [ -f statcast_raw_2026.parquet ]; then
    echo "시즌 parquet 4개가 있어 다운로드를 건너뜁니다."
else
    python 01_download_multiseason.py
fi

python 02_team_assignment_recent.py
python 03_batter_splits_weighted.py
python 04_pitcher_splits_weighted.py
python 05_train_model_weighted.py
python 06_defense_weighted.py
python 07_catcher_throwing.py             # Savant 리더보드 (인터넷 필요)
python 08_sprint_speed_weighted.py
python 09_pitcher_roles_recency.py
python 10_pinch_hit_weighted.py
python 11_pitch_count_fatigue_weighted.py # 09번 결과(pitcher_roles.csv)가 필요
python 12_pitcher_finisher.py
python 13_batting_order_slot.py
python 14_batter_spray.py
python 15_pitch_mix_by_count.py
python 15a_pitch_usage_by_season.py       # 투수 시즌별 구종 비율 (선수 서번트 탭)
python 15b_pitch_locations.py             # 투수 구종별 투구 위치 표본 (선수 서번트 탭 히트맵)
python 15c_pitch_movement.py             # 투수 구종별 무브먼트 표본·리그 평균 (선수 서번트 탭 무브먼트 그래프)
python 15d_swing_locations.py            # 타자 스윙·헛스윙 위치 표본 (선수 서번트 탭 스윙 존 지도)
python 15e_batted_balls.py               # 타자 타구 속도×발사각 표본·배럴 영역 (선수 서번트 탭 타구 산점도)
python 16_pitch_metrics.py
python 17_situation_values.py
python 18_player_status.py                # MLB Stats API (인터넷 필요)
python 19_game_umpires.py                 # MLB Stats API (인터넷 필요, 이어받기 가능)
python 20_umpire_zones.py                 # 19번 결과가 필요
python 21_bullpen_usage.py
python 22_park_effect.py                  # 05번의 park_factors.csv 필요

mkdir -p ../data
for f in player_teams.csv batter_splits_vs_hand_fixed.csv pitcher_splits_vs_hand.csv \
         batter_profiles2.csv pitcher_profiles2.csv pitcher_arsenal.csv \
         batter_pitchtype.csv bvp_records.csv park_factors.csv park_delta.csv \
         pitcher_zone.csv batter_zone.csv model_params3.json \
         fielder_defense.csv catcher_cs.csv sprint_speed.csv \
         pitcher_roles.csv batter_pinchhit.csv pitcher_pitchcount.csv pitcher_finisher.csv \
         batter_lineup_slot.csv batter_spray.csv \
         pitcher_count_mix.csv pitcher_pitch_zone.csv \
         pitcher_pitch_metrics.csv batter_pitch_metrics.csv league_pitch_metrics.csv \
         situation_values.csv league_constants.csv \
         player_status.csv game_umpires.csv umpire_zones.csv rest_effects.csv \
         pitcher_usage_season.csv pitch_locations.csv pitch_movement.csv league_movement.csv swing_locations.csv batted_balls.csv barrel_zone.csv league_zone.csv savant_pct_batter.csv savant_pct_pitcher.csv savant_val_batter.csv savant_val_pitcher.csv pitch_value.csv; do
    if [ -f "$f" ]; then
        cp "$f" ../data/
    else
        echo "없음: $f"
    fi
done

python 23_leverage_table.py               # 원자료 불필요
python 23a_savant_percentiles.py          # Savant 퍼센타일·수치 (인터넷 필요, 선수 서번트 탭)
python 23b_pitch_values.py                # Savant 구종별 RV/100 (인터넷 필요)
python 24_build_app_data.py --write
