"""Match Statcast pitches to MLB play IDs; produce review links, not download grants."""
import argparse
import csv
import time
from pathlib import Path
import uuid
import requests

ROOT=Path(__file__).resolve().parents[1]

def resolve(row, feed):
    # Statcast at_bat_number is one-based; MLB atBatIndex is zero-based.
    plays=feed["liveData"]["plays"]["allPlays"]
    matches=[p for p in plays if p.get("about",{}).get("atBatIndex")==int(row["at_bat_number"])-1]
    if len(matches)!=1:
        raise ValueError("At-bat not uniquely matched")
    play=matches[0]
    role="batter" if row["kind"]=="hitting" else "pitcher"
    if str(play.get("matchup",{}).get(role,{}).get("id"))!=row["player_id"]:
        raise ValueError("Player mismatch")
    events=[e for e in play.get("playEvents",[]) if e.get("isPitch") and e.get("pitchNumber")==int(row["pitch_number"])]
    if len(events)!=1:
        raise ValueError("Pitch not uniquely matched")
    pid=str(uuid.UUID(events[0]["playId"]))
    return pid

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--season",type=int,default=2026)
    p.add_argument("--limit",type=int,default=0,help="Maximum candidates to inspect; 0 means all")
    a=p.parse_args()
    work=ROOT/"motion-work"/str(a.season)
    with (work/"candidates.csv").open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    if a.limit<0:
        p.error("Limit must be nonnegative")
    if a.limit:
        rows=rows[:a.limit]
    cache={}
    fields=["player_id","kind","clip_id","game_pk","at_bat_number","pitch_number","play_id","review_url","status","error","url","source","authorized"]
    output=work/"video-review.csv"
    with requests.Session() as session, output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out={k:row[k] for k in fields[:6]}
            out["authorized"]="no"
            try:
                game=int(row["game_pk"])
                if game not in cache:
                    time.sleep(1)
                    response=session.get(f"https://statsapi.mlb.com/api/v1.1/game/{game}/feed/live",timeout=30)
                    response.raise_for_status()
                    cache[game]=response.json()
                pid=resolve(row,cache[game])
                out.update(play_id=pid,review_url=f"https://baseballsavant.mlb.com/sporty-videos?playId={pid}",status="matched_play_id")
            except (requests.RequestException,ValueError,KeyError,TypeError) as e:
                out.update(status="unresolved",error=str(e))
            writer.writerow(out)
            f.flush()
    print(f"Review {output}. Matched IDs do not establish video availability or download permission.")

if __name__=="__main__":
    main()
