"""
타자 스플릿 (좌/우 투수 상대) — 최근 시즌 가중치 반영판
------------------------------------------------------------
2023~2026 4개 시즌을 합쳐서 집계하되, 단순 평균이 아니라 season_weighting의
가중평균(최근 시즌일수록 크게)을 씁니다.

    pip install pybaseball pandas pyarrow

실행:
    python 03_batter_splits_weighted.py
"""
import pybaseball as pb
from season_weighting import load_combined_statcast, weighted_groupby_mean, weighted_groupby_rate

pb.cache.enable()

df = load_combined_statcast()
valid = df.dropna(subset=["estimated_woba_using_speedangle"]).copy()
valid["is_hardhit"] = (valid["launch_speed"] >= 95).astype(float)

GROUP = ["batter", "stand", "p_throws"]

xwoba = weighted_groupby_mean(valid, GROUP, "estimated_woba_using_speedangle")
xwoba = xwoba.rename(columns={"estimated_woba_using_speedangle": "xwoba", "n": "pa_events"})
xba = weighted_groupby_mean(valid, GROUP, "estimated_ba_using_speedangle")[GROUP + ["estimated_ba_using_speedangle"]].rename(columns={"estimated_ba_using_speedangle": "xba"})
ev = weighted_groupby_mean(valid, GROUP, "launch_speed")[GROUP + ["launch_speed"]].rename(columns={"launch_speed": "avg_launch_speed"})
la = weighted_groupby_mean(valid, GROUP, "launch_angle")[GROUP + ["launch_angle"]].rename(columns={"launch_angle": "avg_launch_angle"})
hardhit = weighted_groupby_rate(valid, GROUP, "is_hardhit")[GROUP + ["is_hardhit"]].rename(columns={"is_hardhit": "hardhit_rate"})

batter_splits = xwoba.merge(xba, on=GROUP, how="left").merge(ev, on=GROUP, how="left") \
                      .merge(la, on=GROUP, how="left").merge(hardhit, on=GROUP, how="left") \
                      .rename(columns={"p_throws": "vs_pitcher_hand"})

ids = batter_splits["batter"].unique().tolist()
print(f"이름 조회 중... (고유 타자 {len(ids)}명)")
lookup = pb.playerid_reverse_lookup(ids, key_type="mlbam")
lookup["player_name"] = lookup["name_last"].str.title() + ", " + lookup["name_first"].str.title()
batter_splits = batter_splits.merge(lookup[["key_mlbam", "player_name"]], left_on="batter", right_on="key_mlbam", how="left").drop(columns=["key_mlbam"])

batter_splits.to_csv("batter_splits_vs_hand_fixed.csv", index=False)
print("저장됨: batter_splits_vs_hand_fixed.csv", batter_splits.shape)
