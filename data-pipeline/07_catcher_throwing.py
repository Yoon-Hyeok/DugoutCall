"""
포수 도루 저지율 — Savant "Catcher Throwing" 리더보드 직접 사용판
------------------------------------------------------------
statcast_catcher_poptime()의 pop_2b_cs/pop_2b_sb는 "저지됐을 때/허용했을 때 각각의
평균 팝타임(초)"이지 저지율이 아니었습니다. 저지율은 Savant의 별도 "Catcher Throwing"
리더보드(sb_attempts, n_cs, rate_cs, pop_time 등)에 있어서 그 CSV를 직접 받습니다.
리그 평균 저지율이 21.5% 전후로 나오면 실제 MLB 평균(약 20%)과 맞는 정상 범위입니다.

    pip install pandas requests

실행:
    python 07_catcher_throwing.py

산출물:
    catcher_cs.csv   (mlbam_id, cs_pct, attempts, pop_time, team, name)
"""
import pandas as pd
import requests
from season_weighting import SEASON_WEIGHTS

MIN_WEIGHTED_ATTEMPTS = 10

frames = []
for year, w in SEASON_WEIGHTS.items():
    url = f"https://baseballsavant.mlb.com/leaderboard/catcher-throwing?year={year}&csv=true"
    print(f"{year}년 Catcher Throwing 리더보드 요청 중...")
    resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    df = pd.read_csv(pd.io.common.BytesIO(resp.content))
    df["season_weight"] = w
    df["season"] = year
    frames.append(df)
    print(f"  {len(df)}명 포수")

raw = pd.concat(frames, ignore_index=True)

rows = []
for pid, g in raw.groupby("player_id"):
    w_attempts = (g["sb_attempts"] * g["season_weight"]).sum()
    if w_attempts < MIN_WEIGHTED_ATTEMPTS:
        continue
    cs_pct = (g["rate_cs"] * g["sb_attempts"] * g["season_weight"]).sum() / w_attempts
    pop = (g["pop_time"] * g["sb_attempts"] * g["season_weight"]).sum() / w_attempts
    rows.append({
        "mlbam_id": int(pid), "cs_pct": round(cs_pct, 4), "attempts": int(g["sb_attempts"].sum()),
        "pop_time": round(pop, 3), "team": g["team_name"].iloc[-1], "name": g["player_name"].iloc[-1],
    })

out = pd.DataFrame(rows)
out.to_csv("catcher_cs.csv", index=False)
league_avg = (out["cs_pct"] * out["attempts"]).sum() / out["attempts"].sum()
print(f"\n저장됨: catcher_cs.csv {out.shape}")
print(f"리그 평균 저지율: {league_avg:.4f} (실제 MLB 평균 약 0.20 근처면 정상)")
print(out.sort_values("cs_pct", ascending=False).head(10).to_string(index=False))
