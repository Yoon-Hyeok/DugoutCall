"""
타자의 시즌별 타구(타구 속도 × 발사각) 표본 — 앱 "선수 서번트" 탭(타자)의 타구 속도 × 발사각 산점도용
------------------------------------------------------------
Statcast 인플레이 타구 중 타구 속도(launch_speed)·발사각(launch_angle)이 있는 것을 시즌별로 가장 최근 MAX_PTS개까지 저장한다(앱 용량 때문).
배럴 여부는 Statcast 의 launch_speed_angle == 6 을 그대로 쓴다(없으면 근사식으로 대체하고 경고를 출력).
배럴 영역 윤곽(앱에서 점선으로 그림)은 전체 데이터에서 배럴로 분류된 타구의 속도(정수 mph)별 최소·최대 발사각으로 만든다.
값은 모두 0.1 단위 정수: 속도 ×10, 발사각 ×10.
산출물
  batted_balls.csv : batter, season, n(시즌 전체 타구 수), pts("속도 발사각 배럴(0/1);…" 오래된 → 최근 순)
  barrel_zone.csv  : mph(정수), la_min, la_max (배럴 영역, 발사각 도)

    python 15e_batted_balls.py
"""
import numpy as np
import pandas as pd
from season_weighting import load_combined_statcast

MAX_PTS, MIN_N = 250, 50
df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
d = df[df["type"] == "X"].dropna(subset=["batter", "launch_speed", "launch_angle"]).copy()
d["season"] = d["season"].astype(int) if "season" in d.columns else pd.to_datetime(d["game_date"]).dt.year
d["game_date"] = pd.to_datetime(d["game_date"])

if "launch_speed_angle" in d.columns:
    d["barrel"] = (d["launch_speed_angle"] == 6).astype(int)
else:
    print("경고: launch_speed_angle 컬럼이 없어 배럴을 근사식(98mph 26~30°, 1mph 마다 아래 1°·위 1.11° 확대)으로 계산합니다.")
    v, a = d["launch_speed"], d["launch_angle"]
    d["barrel"] = ((v >= 98) & (a >= (26 - (v - 98)).clip(lower=8)) & (a <= (30 + 1.11 * (v - 98)).clip(upper=50))).astype(int)

# 배럴 영역: 정수 mph(내림)별 최소·최대 발사각
b = d[d["barrel"] == 1]
zone = b.groupby(b["launch_speed"].astype(int))["launch_angle"].agg(la_min="min", la_max="max").reset_index().rename(columns={"launch_speed": "mph"})
zone = zone[(zone["mph"] >= 98) & (zone["mph"] <= 120)].round({"la_min": 1, "la_max": 1})
zone.to_csv("barrel_zone.csv", index=False)
print("저장됨: barrel_zone.csv", zone.shape)

d = d.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"])   # 오래된 → 최근 순
rows = []
for (bid, season), g in d.groupby(["batter", "season"]):
    if len(g) < MIN_N:
        continue
    t = g.iloc[-MAX_PTS:]
    ev = np.round(t["launch_speed"].to_numpy(dtype=float) * 10).astype(int)
    la = np.round(t["launch_angle"].to_numpy(dtype=float) * 10).astype(int)
    rows.append({"batter": int(bid), "season": int(season), "n": len(g),
                 "pts": ";".join(f"{e} {l} {k}" for e, l, k in zip(ev, la, t["barrel"].to_numpy()))})
out = pd.DataFrame(rows)
out.to_csv("batted_balls.csv", index=False)
print("저장됨: batted_balls.csv", out.shape)
