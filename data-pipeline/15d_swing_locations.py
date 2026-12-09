"""
타자의 시즌별 타격(공을 맞힌 스윙)·헛스윙 위치 표본 — 앱 "선수 서번트" 탭(타자)의 스윙 존 지도용
------------------------------------------------------------
Statcast 투구 좌표(plate_x, plate_z, 단위 피트, 포수 시점) 중 타자가 배트에 맞힌 공(타격 = 파울 + 인플레이)과 헛스윙한 공의 위치를
시즌별로 가장 최근 것부터 저장한다(앱 용량 때문. 타격은 MAX_CONTACT개, 헛스윙은 MAX_WHIFF개까지).
스윙·헛스윙 정의는 16번 등과 같은 pitch_utils.SWING_DESC / WHIFF_DESC 이고, 번트 시도(foul_bunt, missed_bunt, bunt_foul_tip)는 둘 다에서 뺀다.
타격 = 스윙 − 헛스윙 − 번트. (헛스윙은 타격에 포함되지 않는다)
좌표는 0.1피트 단위 정수: x 는 홈플레이트 중앙이 0, z 는 지면 기준 높이.
산출물
  swing_locations.csv : batter, season, n_contact(시즌 전체 타격 수), n_whiff(시즌 전체 헛스윙 수), contact_pts("x z;x z;…"), whiff_pts

    python 15d_swing_locations.py
"""
import numpy as np
import pandas as pd
from pitch_utils import SWING_DESC, WHIFF_DESC
from season_weighting import load_combined_statcast

MAX_CONTACT, MAX_WHIFF, MIN_SWING = 150, 60, 50   # MIN_SWING: 시즌 스윙(번트 제외)이 이보다 적은 타자는 제외
BUNT_DESC = {"foul_bunt", "missed_bunt", "bunt_foul_tip"}
df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
d = df.dropna(subset=["batter", "plate_x", "plate_z", "description"]).copy()
d["season"] = d["season"].astype(int) if "season" in d.columns else pd.to_datetime(d["game_date"]).dt.year
d["game_date"] = pd.to_datetime(d["game_date"])
d = d[d["description"].isin(SWING_DESC - BUNT_DESC)]
d = d.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"])   # 오래된 투구 → 최근 투구 순


def pack(g):
    xs = np.round(g["plate_x"].to_numpy(dtype=float) * 10).astype(int)
    zs = np.round(g["plate_z"].to_numpy(dtype=float) * 10).astype(int)
    return ";".join(f"{x} {z}" for x, z in zip(xs, zs))


rows = []
for (bid, season), g in d.groupby(["batter", "season"]):
    if len(g) < MIN_SWING:
        continue
    is_whiff = g["description"].isin(WHIFF_DESC)
    w, c = g[is_whiff], g[~is_whiff]
    rows.append({"batter": int(bid), "season": int(season), "n_contact": len(c), "n_whiff": len(w),
                 "contact_pts": pack(c.iloc[-MAX_CONTACT:]), "whiff_pts": pack(w.iloc[-MAX_WHIFF:])})
out = pd.DataFrame(rows)
out.to_csv("swing_locations.csv", index=False)
print("저장됨: swing_locations.csv", out.shape)
