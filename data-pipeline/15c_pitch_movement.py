"""
투수의 시즌별·구종별 무브먼트(회전으로 인한 변화량) 표본 — 앱 "선수 서번트" 탭의 무브먼트 그래프용
------------------------------------------------------------
Statcast pfx_x, pfx_z(단위 피트)를 인치로 바꿔 저장한다. pfx_z 는 중력 낙차를 뺀 값(induced break)이다.
  · 가로: 투수 시점에서 오른쪽(3루 쪽)이 +  → -pfx_x. (Statcast pfx_x 는 포수 시점이라 부호를 뒤집는다)
  · 세로: 위쪽이 +  → pfx_z 그대로
  · 점은 시즌·구종별로 가장 최근에 던진 MAX_PTS구까지, 0.5인치 단위 정수로 저장(앱 용량 때문. 구종당 MIN_N구 미만은 제외)
  · 구속·구종 수는 시즌 전체 투구 기준. 팔 각도는 그 시즌 arm_angle 의 중앙값(없으면 빈칸)
산출물
  pitch_movement.csv  : pitcher, season, hand(R/L), arm_angle, total(그 시즌 전체 투구 수), pitch_type, n, mph, pts("x z;x z;…" 0.5인치 정수)
  league_movement.csv : season, hand, pitch_type, n, x, z, mph  (리그 평균 — 투구 전체 평균, 구종·투구 손별, n 이 MIN_LEAGUE_N 미만이면 제외)

    python 15c_pitch_movement.py
"""
import numpy as np
import pandas as pd
from season_weighting import load_combined_statcast

MAX_PTS, MIN_N, MIN_LEAGUE_N = 100, 30, 300
df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
d = df.dropna(subset=["pitch_type", "pitcher", "pfx_x", "pfx_z", "p_throws"]).copy()
d["season"] = d["season"].astype(int) if "season" in d.columns else pd.to_datetime(d["game_date"]).dt.year
d["game_date"] = pd.to_datetime(d["game_date"])
d["x"] = -d["pfx_x"].astype(float) * 12      # 인치, 투수 시점 오른쪽(3루 쪽)이 +
d["z"] = d["pfx_z"].astype(float) * 12       # 인치, 위쪽이 +
d = d.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"])   # 오래된 투구 → 최근 투구 순
has_arm = "arm_angle" in d.columns

rows = []
for (pid, season), gp in d.groupby(["pitcher", "season"]):
    hand = gp["p_throws"].mode().iloc[0]
    arm = gp["arm_angle"].median() if has_arm and gp["arm_angle"].notna().any() else np.nan
    total = len(gp)
    for pt, g in gp.groupby("pitch_type"):
        n_all = len(g)
        if n_all < MIN_N:
            continue
        mph = g["release_speed"].mean() if "release_speed" in g.columns else np.nan
        g = g.iloc[-MAX_PTS:]
        xs = np.round(g["x"].to_numpy() * 2).astype(int)
        zs = np.round(g["z"].to_numpy() * 2).astype(int)
        rows.append({"pitcher": int(pid), "season": int(season), "hand": hand, "arm_angle": round(arm, 1) if arm == arm else "",
                     "total": total, "pitch_type": pt, "n": n_all, "mph": round(mph, 1) if mph == mph else "",
                     "pts": ";".join(f"{x} {z}" for x, z in zip(xs, zs))})
out = pd.DataFrame(rows)
out.to_csv("pitch_movement.csv", index=False)
print("저장됨: pitch_movement.csv", out.shape)

agg = (d.groupby(["season", "p_throws", "pitch_type"])
         .agg(n=("x", "size"), x=("x", "mean"), z=("z", "mean"), mph=("release_speed", "mean")).reset_index()
         .rename(columns={"p_throws": "hand"}))
agg = agg[agg["n"] >= MIN_LEAGUE_N].round({"x": 2, "z": 2, "mph": 1})
agg.to_csv("league_movement.csv", index=False)
print("저장됨: league_movement.csv", agg.shape)
