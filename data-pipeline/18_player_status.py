"""
선수 현역/은퇴 여부 — MLB 공식 Stats API
------------------------------------------------------------
statsapi.mlb.com 의 people 엔드포인트에서 선수별 active(현역) 플래그를 받아
player_status.csv 로 저장합니다. 24_build_app_data.py 가 이 파일을 읽어
active == False(은퇴/비현역)인 선수를 타자·투수 목록에서 뺍니다.

    pip install requests pandas

실행:
    python 18_player_status.py

입력: player_teams.csv (02번 산출물, 선수 id 목록으로 사용)
산출물: player_status.csv  (mlbam_id, name, active, last_played)
"""
import pandas as pd, requests
from season_weighting import DATA_DIR

ids = pd.read_csv(DATA_DIR / "player_teams.csv").mlbam_id.astype(int).tolist()
rows = []
for i in range(0, len(ids), 100):
    chunk = ids[i:i + 100]
    r = requests.get("https://statsapi.mlb.com/api/v1/people",
                     params={"personIds": ",".join(map(str, chunk))}, timeout=30)
    r.raise_for_status()
    for p in r.json().get("people", []):
        rows.append({"mlbam_id": p["id"], "name": p.get("fullName"), "active": bool(p.get("active")),
                     "last_played": p.get("lastPlayedDate")})
    print(f"{min(i + 100, len(ids))}/{len(ids)}")
out = pd.DataFrame(rows).sort_values("mlbam_id")
out.to_csv("player_status.csv", index=False)
print("저장됨: player_status.csv", out.shape, "| 은퇴/비현역:", int((~out.active).sum()), "명")
