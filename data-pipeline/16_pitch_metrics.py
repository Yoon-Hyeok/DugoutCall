"""
구종별 투구당 지표 — 투수(허용) / 타자(상대한 공) / 리그 기준(카운트 구간별)
------------------------------------------------------------
지표는 모두 '투구 1개당' 값입니다 (그래서 구종끼리, 선수끼리 바로 곱해 비교할 수 있음).
  swing_pp  스윙 비율          whiff_pp  헛스윙 비율      bip_pp  인플레이 비율
  gb_pp     땅볼 인플레이 비율  air_pp    뜬공·라인드라이브·팝업 인플레이 비율
  k_pp      그 공으로 삼진이 끝난 비율
  damage_pp 투구당 기대 피해 = 인플레이일 때 기대 wOBA(estimated_woba_using_speedangle)의 합 ÷ 투구수
산출물
  pitcher_pitch_metrics.csv : pitcher, pitch_type, n, 위 지표들
  batter_pitch_metrics.csv  : batter,  pitch_type, n, 위 지표들
  league_pitch_metrics.csv  : bucket('all' 포함), pitch_type, n, 위 지표들
  league_zone.csv           : zone(1~9·11~14), n(인플레이 가중 타구수), xwoba(인플레이 타구 xwOBA 가중 평균) — 코스 순위 기준(58·59번)

    python 16_pitch_metrics.py
"""
import pandas as pd
from season_weighting import load_combined_statcast
from pitch_utils import add_pitch_flags, weighted_rates

MIN_N = 20   # 선수×구종 가중 투구수가 이보다 작으면 제외

df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
d = add_pitch_flags(df)

for who, col, fname in (("투수", "pitcher", "pitcher_pitch_metrics.csv"), ("타자", "batter", "batter_pitch_metrics.csv")):
    m = weighted_rates(d, [col, "pitch_type"])
    m = m[m["n"] >= MIN_N].round(4)
    m.to_csv(fname, index=False)
    print(f"저장됨: {fname}", m.shape, f"({who} {m[col].nunique()}명)")

by_bucket = weighted_rates(d, ["bucket", "pitch_type"])
allb = weighted_rates(d.assign(bucket="all"), ["bucket", "pitch_type"])
league = pd.concat([allb, by_bucket], ignore_index=True).round(5)
league.to_csv("league_pitch_metrics.csv", index=False)
print("저장됨: league_pitch_metrics.csv", league.shape)

# 존별 리그 평균 타구 질 (인플레이만, 가중 평균) — 앱 코스 추천이 이 순서로 존을 고른다
import numpy as np
zb = d[(d["bip"] == 1) & d["zone"].notna()].copy()
zb["zone"] = zb["zone"].astype(int)
lz = zb.groupby("zone").apply(lambda g: pd.Series({"n": g["w"].sum(), "xwoba": np.average(g["xw_bip"], weights=g["w"])}), include_groups=False).reset_index()
lz = lz[lz["zone"].isin(list(range(1, 10)) + [11, 12, 13, 14])].round(4)
lz.to_csv("league_zone.csv", index=False)
print("저장됨: league_zone.csv", lz.shape)
