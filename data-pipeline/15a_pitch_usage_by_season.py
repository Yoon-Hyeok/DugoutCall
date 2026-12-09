"""
투수의 시즌별 구종 사용 비율 (상대 타자 좌/우별) — 앱 "선수 서번트" 탭의 구종 비율 시즌 선택용
------------------------------------------------------------
산출물
  pitcher_usage_season.csv : pitcher, season, stand(L/R), pitch_type, n   (정규시즌 실제 투구 수, 시즌 가중치 없음)

    python 15a_pitch_usage_by_season.py
"""
import pandas as pd
from season_weighting import load_combined_statcast

df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
d = df.dropna(subset=["pitch_type", "stand", "pitcher"])
d = d[d["stand"].isin(["L", "R"])].copy()
d["season"] = d["season"].astype(int) if "season" in d.columns else pd.to_datetime(d["game_date"]).dt.year
g = d.groupby(["pitcher", "season", "stand", "pitch_type"]).size().reset_index(name="n")
g["pitcher"] = g["pitcher"].astype("int64")
g.to_csv("pitcher_usage_season.csv", index=False)
print("저장됨: pitcher_usage_season.csv", g.shape)
