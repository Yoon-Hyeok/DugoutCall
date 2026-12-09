"""
타자별 타구 방향(수비 포지션별 타구 비율)
------------------------------------------------------------
각 타자의 인플레이 타구가 어느 수비수 쪽(1B/2B/3B/SS/LF/CF/RF)으로 가는지 비율을 구합니다.
앱은 이 비율로 수비진 보정을 가중합니다 → 타자가 자주 보내는 방향의 수비수가 더 크게 반영됩니다.
(hit_location 은 수비 포지션 번호라서 좌/우타 구분 없이 그대로 쓸 수 있습니다.)

시즌 가중치(season_weighting.SEASON_WEIGHTS)를 반영하며, share 는 "모든 인플레이 타구 중 그 포지션 쪽 비율"
(내야 땅볼 방향 불명 등 위치 정보가 없는 타구는 분모에서 제외)입니다.

    python 14_batter_spray.py          # -> batter_spray.csv
"""
import pandas as pd
from season_weighting import load_combined_statcast

POS_MAP = {3: "1B", 4: "2B", 5: "3B", 6: "SS", 7: "LF", 8: "CF", 9: "RF"}
MIN_WEIGHTED_BIP = 30   # 가중 표본이 이보다 적으면 제외(앱은 균등 가중으로 대체)

df = load_combined_statcast()
bip = df[(df["type"] == "X")].dropna(subset=["hit_location"]).copy()
bip["hit_location"] = bip["hit_location"].astype(int)
bip = bip[bip["hit_location"].isin(POS_MAP)]

rows = []
for bid, g in bip.groupby("batter"):
    tot = g["season_weight"].sum()
    if tot < MIN_WEIGHTED_BIP:
        continue
    for loc, pos in POS_MAP.items():
        w = g.loc[g["hit_location"] == loc, "season_weight"].sum()
        rows.append({"batter": int(bid), "position": pos, "share": round(w / tot, 4), "bip": len(g)})

out = pd.DataFrame(rows)
out.to_csv("batter_spray.csv", index=False)
print("저장됨: batter_spray.csv", out.shape, "타자", out["batter"].nunique(), "명")
