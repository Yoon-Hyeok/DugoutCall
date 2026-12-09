"""
투수 스플릿 (상대 타자 좌/우) — 최근 시즌 가중치 반영판
------------------------------------------------------------
03_batter_splits_weighted.py의 투수 버전입니다 (이전에 빠뜨렸던 파일).

    pip install pybaseball pandas pyarrow

실행:
    python 04_pitcher_splits_weighted.py

산출물:
    pitcher_splits_vs_hand.csv
"""
import pybaseball as pb
from season_weighting import load_combined_statcast, weighted_groupby_mean, weighted_groupby_rate

pb.cache.enable()

df = load_combined_statcast()
valid = df.dropna(subset=["estimated_woba_using_speedangle"]).copy()
valid["is_hardhit"] = (valid["launch_speed"] >= 95).astype(float)
valid["is_k"] = (valid["events"] == "strikeout").astype(float)
valid["is_bb"] = (valid["events"] == "walk").astype(float)

GROUP = ["pitcher", "p_throws", "stand"]

xwoba = weighted_groupby_mean(valid, GROUP, "estimated_woba_using_speedangle")
xwoba = xwoba.rename(columns={"estimated_woba_using_speedangle": "xwoba_allowed", "n": "pa_events"})
xba = weighted_groupby_mean(valid, GROUP, "estimated_ba_using_speedangle")[GROUP + ["estimated_ba_using_speedangle"]].rename(columns={"estimated_ba_using_speedangle": "xba_allowed"})
ev = weighted_groupby_mean(valid, GROUP, "launch_speed")[GROUP + ["launch_speed"]].rename(columns={"launch_speed": "avg_exit_velo_allowed"})
hardhit = weighted_groupby_rate(valid, GROUP, "is_hardhit")[GROUP + ["is_hardhit"]].rename(columns={"is_hardhit": "hardhit_rate_allowed"})
k_rate = weighted_groupby_rate(valid, GROUP, "is_k")[GROUP + ["is_k"]].rename(columns={"is_k": "k_rate"})
bb_rate = weighted_groupby_rate(valid, GROUP, "is_bb")[GROUP + ["is_bb"]].rename(columns={"is_bb": "bb_rate"})

pitcher_splits = xwoba.merge(xba, on=GROUP, how="left").merge(ev, on=GROUP, how="left") \
                       .merge(hardhit, on=GROUP, how="left").merge(k_rate, on=GROUP, how="left") \
                       .merge(bb_rate, on=GROUP, how="left").rename(columns={"stand": "vs_batter_stand"})

ids = pitcher_splits["pitcher"].unique().tolist()
print(f"이름 조회 중... (고유 투수 {len(ids)}명)")
lookup = pb.playerid_reverse_lookup(ids, key_type="mlbam")
lookup["player_name"] = lookup["name_last"].str.title() + ", " + lookup["name_first"].str.title()
pitcher_splits = pitcher_splits.merge(lookup[["key_mlbam", "player_name"]], left_on="pitcher", right_on="key_mlbam", how="left").drop(columns=["key_mlbam"])

pitcher_splits.to_csv("pitcher_splits_vs_hand.csv", index=False)
print("저장됨: pitcher_splits_vs_hand.csv", pitcher_splits.shape)
