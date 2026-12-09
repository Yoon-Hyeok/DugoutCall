#!/bin/bash
# 검증·백테스트 전체 실행. 앱 데이터는 바꾸지 않고 결과를 화면과 CSV 로만 냅니다.
# statcast_raw_*.parquet 와 23_leverage_table.py 산출물(../src/data/leverage.json)이 필요합니다.
#
#   cd data-pipeline && ./run_validation.sh

set -e

python 25_model_leakage_check.py
python 26_risp_reliability.py
python 27_validate_tilt.py
python 28_backtest_layers.py
python 29_backtest_lineup.py
python 30_backtest_pitching_change.py
python 31_backtest_variants.py
python 32_backtest_substitutions.py
python 33_backtest_situational.py
python 34_backtest_shift_defense.py
python 35_backtest_final.py
python 36_backtest_calibration.py
python 37_backtest_park_handedness.py
python 38_validate_leverage.py
python 39_validate_pitch_advice.py
python 40_validate_today_mix.py
python 41_grid_pitching_change.py
python 42_bullpen_signal.py
python 43_backtest_season_weights.py
python 44_backtest_min_samples.py
python 45_backtest_split_shrink.py
python 46_backtest_role_halflife.py
python 47_validate_reliever_pitchcount.py
python 48_backtest_closer_rule.py
python 49_backtest_ttop.py
python 50_backtest_bvp.py
python 51_validate_pitch_reasons.py
python 52_backtest_profile_shrink.py
python 53_validate_pitch_by_type.py
python 54_experiment_type_shrink.py
python 55_validate_low_sample_flag.py
python 56_validate_split_only_ranking.py
python 57_validate_pitch_situational.py
python 58_validate_pitch_zone.py
python 59_experiment_zone_shrink.py
python 60_validate_zone_outside.py
python 61_validate_zone_runvalue.py
python 62_validate_situational_runvalue.py
python 63_check_app_pitch_advice.py
