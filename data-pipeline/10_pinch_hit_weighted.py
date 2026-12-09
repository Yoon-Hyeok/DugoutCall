"""
대타 전용 지표 — 최근 시즌 가중치 반영판
------------------------------------------------------------
"그 경기 첫 타석이 4회 이후"인 타자를 대타로 간주한 근사치입니다(대타 기록을 따로 받지 않음).

    pip install pybaseball pandas pyarrow

실행:
    python 10_pinch_hit_weighted.py

산출물:
    batter_pinchhit.csv
"""
import pandas as pd
from season_weighting import load_combined_statcast, wavg

df = load_combined_statcast()
df = df.dropna(subset=["estimated_woba_using_speedangle"]).copy()

pa = df.sort_values("pitch_number").groupby(["game_pk", "at_bat_number"]).tail(1).copy()

first_pa = pa.sort_values(["game_pk", "at_bat_number"]).groupby(["game_pk", "batter"]).head(1).copy()
first_pa["as_sub"] = first_pa["inning"] >= 4
sub_keys = set(zip(first_pa.loc[first_pa["as_sub"], "game_pk"], first_pa.loc[first_pa["as_sub"], "batter"]))
pa["is_sub_game"] = pa.apply(lambda r: (r["game_pk"], r["batter"]) in sub_keys, axis=1)

ph_rows = []
for bid, g in pa.groupby("batter"):
    ph = g[g["is_sub_game"]]
    if ph["season_weight"].sum() < 15:
        continue
    ph_rows.append({
        "batter_id": bid,
        "xwoba_pinchhit": round(wavg(ph["estimated_woba_using_speedangle"], ph["season_weight"]), 4), "pa_pinchhit": len(ph),
        "xwoba_overall": round(wavg(g["estimated_woba_using_speedangle"], g["season_weight"]), 4),
    })
pd.DataFrame(ph_rows).to_csv("batter_pinchhit.csv", index=False)
print("저장됨: batter_pinchhit.csv", len(ph_rows))
