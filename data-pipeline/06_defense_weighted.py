"""
포지션별 수비 효율 — 최근 시즌 가중치 반영판
------------------------------------------------------------
수비수가 처리한 인플레이 타구의 (실제 안타 − 기대 안타율) 잔차를 가중 평균합니다.

    pip install pybaseball pandas pyarrow

실행:
    python 06_defense_weighted.py

산출물:
    fielder_defense.csv
"""
import numpy as np
import pandas as pd
import pybaseball as pb
from season_weighting import load_combined_statcast, wavg

pb.cache.enable()

df = load_combined_statcast()
df["bat_home"] = (df["inning_topbot"].str.lower() == "bot").astype(int)
df["fielding_team"] = np.where(df["bat_home"] == 1, df["away_team"], df["home_team"])

bip = df.dropna(subset=["estimated_ba_using_speedangle", "events"]).copy()
bip = bip[bip["type"] == "X"].copy()
HIT_EVENTS = {"single", "double", "triple", "home_run"}
bip["is_hit"] = bip["events"].isin(HIT_EVENTS).astype(int)
bip["residual"] = bip["is_hit"] - bip["estimated_ba_using_speedangle"]

# 선수(포지션)별 수비효율: 가중 잔차 평균, 가중 표본 15 이상
POS_MAP = {3: "1B", 4: "2B", 5: "3B", 6: "SS", 7: "LF", 8: "CF", 9: "RF"}
FIELDER_COL = {3: "fielder_3", 4: "fielder_4", 5: "fielder_5", 6: "fielder_6",
               7: "fielder_7", 8: "fielder_8", 9: "fielder_9"}

fielder_rows = []
bip_loc = bip.dropna(subset=["hit_location"]).copy()
bip_loc["hit_location"] = bip_loc["hit_location"].astype(int)
for loc, pos_name in POS_MAP.items():
    col = FIELDER_COL[loc]
    sub = bip_loc[bip_loc["hit_location"] == loc].dropna(subset=[col])
    for fid, g in sub.groupby(col):
        w_n = g["season_weight"].sum()
        if w_n < 15:
            continue
        factor = wavg(g["residual"], g["season_weight"])
        fielder_rows.append({"mlbam_id": int(fid), "position": pos_name, "factor": round(factor, 4), "bip": len(g)})
fielder_defense = pd.DataFrame(fielder_rows)

if len(fielder_defense):
    ids = fielder_defense["mlbam_id"].unique().tolist()
    lookup = pb.playerid_reverse_lookup(ids, key_type="mlbam")
    lookup["name"] = lookup["name_last"].str.title() + ", " + lookup["name_first"].str.title()
    fielder_defense = fielder_defense.merge(lookup[["key_mlbam", "name"]], left_on="mlbam_id", right_on="key_mlbam", how="left").drop(columns=["key_mlbam"])

fielder_defense.to_csv("fielder_defense.csv", index=False)
print("저장됨: fielder_defense.csv", fielder_defense.shape)
