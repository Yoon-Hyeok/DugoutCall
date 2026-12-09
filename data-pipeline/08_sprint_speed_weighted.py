"""
스프린트 스피드 — 최근 시즌 가중치 반영판
------------------------------------------------------------
스프린트 스피드는 매 시즌 변하는 신체 능력치라서, 2023~2026 리더보드를 받아 최근 시즌 가중 평균으로 합칩니다.
대주자 추천에 쓰입니다.

    pip install pybaseball pandas pyarrow

실행:
    python 08_sprint_speed_weighted.py

산출물:
    sprint_speed.csv
"""
import pandas as pd
import pybaseball as pb
from season_weighting import wavg, SEASON_WEIGHTS

pb.cache.enable()

# 시즌별로 받아서 가중평균
speed_frames = []
for year, w in SEASON_WEIGHTS.items():
    try:
        sp = pb.statcast_sprint_speed(year, min_opp=5)
    except Exception as e:
        print(f"{year}년 스프린트 스피드 조회 실패, 건너뜀: {e}")
        continue
    id_col = "player_id" if "player_id" in sp.columns else [c for c in sp.columns if "id" in c.lower()][0]
    speed_col = [c for c in sp.columns if "sprint" in c.lower() or "speed" in c.lower()][0]
    name_col = "name" if "name" in sp.columns else [c for c in sp.columns if "name" in c.lower()][0]
    sp = sp[[id_col, speed_col, name_col]].rename(columns={id_col: "mlbam_id", speed_col: "sprint_speed", name_col: "name"})
    sp["season_weight"] = w
    speed_frames.append(sp)

speed_all = pd.concat(speed_frames, ignore_index=True)
speed_rows = []
for pid, g in speed_all.groupby("mlbam_id"):
    val = wavg(g["sprint_speed"], g["season_weight"])
    speed_rows.append({"mlbam_id": pid, "sprint_speed": round(val, 2), "name": g["name"].iloc[-1]})
speed_out = pd.DataFrame(speed_rows)
speed_out.to_csv("sprint_speed.csv", index=False)
print("저장됨: sprint_speed.csv", speed_out.shape)
