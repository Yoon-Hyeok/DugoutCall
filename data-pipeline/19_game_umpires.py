"""
경기별 주심(홈플레이트 심판) — MLB 공식 Stats API
------------------------------------------------------------
Statcast에는 심판 정보가 없어서, 공식 API의 일정(schedule) 응답에서 경기마다 주심을 가져옵니다.
statcast_raw_*.parquet 에 들어 있는 game_pk 만 대상으로 하며, 이미 받은 경기는 건너뜁니다(이어받기 가능).

    pip install requests pandas pyarrow

실행:
    python 19_game_umpires.py

입력: statcast_raw_*.parquet (01번 산출물)
산출물: game_umpires.csv  (game_pk, game_date, ump_id, ump_name)
"""
import time
import pandas as pd
import requests
from pathlib import Path
from season_weighting import load_combined_statcast

OUT = "game_umpires.csv"
df = load_combined_statcast()
games = df[["game_pk", "game_date"]].drop_duplicates("game_pk").copy()
games["game_date"] = pd.to_datetime(games["game_date"]).dt.strftime("%Y-%m-%d")
want = set(games.game_pk.astype(int))

done = pd.read_csv(OUT) if Path(OUT).exists() else pd.DataFrame(columns=["game_pk", "game_date", "ump_id", "ump_name"])
have = set(done.game_pk.astype(int))
todo = games[~games.game_pk.astype(int).isin(have)]
print(f"전체 {len(want)}경기, 이미 받음 {len(have & want)}경기, 새로 받을 경기 {len(todo)}")
if todo.empty:
    raise SystemExit("새로 받을 경기가 없습니다.")

# 날짜 구간을 15일씩 끊어서 요청 (경기 수가 많아도 응답이 너무 커지지 않게)
dates = pd.to_datetime(todo.game_date)
rows = []
start, end = dates.min(), dates.max()
cur = start
while cur <= end:
    nxt = min(cur + pd.Timedelta(days=14), end)
    params = {"sportId": 1, "startDate": cur.strftime("%Y-%m-%d"), "endDate": nxt.strftime("%Y-%m-%d"),
              "hydrate": "officials", "gameType": "R"}
    for attempt in range(4):
        try:
            r = requests.get("https://statsapi.mlb.com/api/v1/schedule", params=params, timeout=40)
            r.raise_for_status()
            break
        except Exception as e:
            if attempt == 3:
                raise
            print(f"  재시도({attempt + 1}): {e}")
            time.sleep(2 * (attempt + 1))
    for day in r.json().get("dates", []):
        for g in day.get("games", []):
            pk = int(g["gamePk"])
            if pk not in want or pk in have:
                continue
            for o in g.get("officials", []) or []:
                if o.get("officialType") == "Home Plate":
                    rows.append({"game_pk": pk, "game_date": day["date"], "ump_id": o["official"]["id"],
                                 "ump_name": o["official"]["fullName"]})
                    break
    print(f"{cur:%Y-%m-%d} ~ {nxt:%Y-%m-%d}  (누적 {len(rows)}경기)")
    cur = nxt + pd.Timedelta(days=1)
    time.sleep(0.3)

out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("game_pk").sort_values("game_pk")
out.to_csv(OUT, index=False)
missing = len(want - set(out.game_pk.astype(int)))
print(f"저장됨: {OUT} {out.shape} | 주심을 못 찾은 경기 {missing}개 | 주심 {out.ump_id.nunique()}명")
