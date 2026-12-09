"""
투수 결정구(피니셔) 산출 — 최근 시즌 가중치 반영판
------------------------------------------------------------
결정구 = 2스트라이크 카운트에서 가장 많이 던진 구종 (시즌 가중 투구 수 기준).
  - 2스트라이크 가중 투구 수가 MIN_TWO_STRIKE_W 미만인 구종은 후보에서 제외.

    pip install pybaseball pandas pyarrow

실행:
    python 12_pitcher_finisher.py

산출물:
    pitcher_finisher.csv  (pitcher, finisher_pitch, two_strike_share, two_strike_w)
"""
import pandas as pd
from season_weighting import load_combined_statcast

MIN_TWO_STRIKE_W = 10.0

df = load_combined_statcast()
two = df.dropna(subset=["pitch_type"])
two = two[two["strikes"] == 2]

g = two.groupby(["pitcher", "pitch_type"])["season_weight"].sum().reset_index(name="two_w")
g["share"] = g["two_w"] / g.groupby("pitcher")["two_w"].transform("sum")  # 비중은 필터 전 전체 대비
g = g[g["two_w"] >= MIN_TWO_STRIKE_W]
top = g.sort_values("two_w", ascending=False).drop_duplicates("pitcher")

out = pd.DataFrame({
    "pitcher": top["pitcher"].astype(int),
    "finisher_pitch": top["pitch_type"],
    "two_strike_share": top["share"].round(4),
    "two_strike_w": top["two_w"].round(2),
}).sort_values("pitcher")
out.to_csv("pitcher_finisher.csv", index=False)
print("저장됨: pitcher_finisher.csv", out.shape)
print(out["finisher_pitch"].value_counts().head(10))
