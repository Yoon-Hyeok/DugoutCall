"""
투수의 시즌별·구종별 투구 위치 표본 — 앱 "선수 서번트" 탭의 투구 위치 히트맵(밀도)용
------------------------------------------------------------
Statcast 투구 좌표(plate_x, plate_z, 단위 피트, 포수 시점)를 시즌·구종별로 가장 최근에 던진 MAX_PTS구까지 저장한다(앱 용량 때문. 구종당 MIN_N구 미만은 제외).
좌표는 0.1피트 단위 정수로 저장: x 는 홈플레이트 중앙이 0, z 는 지면 기준 높이.
산출물
  pitch_locations.csv : pitcher, season, pitch_type, n(정규시즌 해당 구종 전체 투구 수), pts("x z;x z;…" 0.1피트 정수)

    python 15b_pitch_locations.py
"""
import numpy as np
import pandas as pd
from season_weighting import load_combined_statcast

MAX_PTS, MIN_N = 120, 30
df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
d = df.dropna(subset=["pitch_type", "pitcher", "plate_x", "plate_z"]).copy()
d["season"] = d["season"].astype(int) if "season" in d.columns else pd.to_datetime(d["game_date"]).dt.year
d["game_date"] = pd.to_datetime(d["game_date"])
d = d.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"])   # 오래된 투구 → 최근 투구 순
rows = []
for (pid, season, pt), g in d.groupby(["pitcher", "season", "pitch_type"]):
    n_all = len(g)
    if n_all < MIN_N:
        continue
    if n_all > MAX_PTS:
        g = g.iloc[-MAX_PTS:]   # 그 시즌 가장 최근 투구
    xs = np.round(g["plate_x"].to_numpy(dtype=float) * 10).astype(int)
    zs = np.round(g["plate_z"].to_numpy(dtype=float) * 10).astype(int)
    rows.append({"pitcher": int(pid), "season": int(season), "pitch_type": pt, "n": n_all,
                 "pts": ";".join(f"{x} {z}" for x, z in zip(xs, zs))})
out = pd.DataFrame(rows)
out.to_csv("pitch_locations.csv", index=False)
print("저장됨: pitch_locations.csv", out.shape)
