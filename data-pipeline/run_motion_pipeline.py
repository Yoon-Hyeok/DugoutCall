"""Collect Statcast candidates, then process explicitly authorized video URLs."""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from datetime import date

ROOT=Path(__file__).resolve().parents[1]
TARGETS=[(660271,"hitting",10),(660271,"pitching",10),(592450,"hitting",10),(665742,"hitting",10),(808967,"pitching",10),(694973,"pitching",10),(669373,"pitching",10)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--season",type=int,default=2026)
    p.add_argument("--player-id",type=int)
    p.add_argument("--kind",choices=["hitting","pitching"])
    p.add_argument("--limit",type=int)
    p.add_argument("--candidate-multiplier",type=int,default=5)
    p.add_argument("--collect-only",action="store_true")
    p.add_argument("--approved",type=Path)
    p.add_argument("--model",type=Path,default=ROOT/"models/pose_landmarker_heavy.task")
    a=p.parse_args()
    if a.limit is not None and a.limit<1 or a.candidate_multiplier<1:
        p.error("Positive limits required")
    targets=[(i,k,a.limit or n) for i,k,n in TARGETS if (not a.player_id or i==a.player_id) and (not a.kind or k==a.kind)]
    if a.player_id and a.kind and not targets:
        targets=[(a.player_id,a.kind,a.limit or 10)]
    if not targets:
        p.error("No matching targets")
    work=ROOT/"motion-work"/str(a.season)
    work.mkdir(parents=True,exist_ok=True)
    candidates=work/"candidates.csv"
    if a.collect_only or not candidates.exists():
        from pybaseball import statcast_batter,statcast_pitcher
        import pandas as pd
        rows=[]
        for i,k,n in targets:
            start=f"{a.season}-03-01"
            end=min(date.today(),date(a.season,11,30)).isoformat()
            if end<start:
                raise SystemExit("Season has not started")
            df=(statcast_batter if k=="hitting" else statcast_pitcher)(start,end,i)
            if df.empty:
                continue
            df=df[df.game_type.eq("R")]
            if k=="hitting":
                df=df[df.description.isin(["hit_into_play","foul","swinging_strike","swinging_strike_blocked","foul_tip"])]
            df=df.dropna(subset=["game_pk","at_bat_number","pitch_number"]).sort_values(["game_date","game_pk","at_bat_number","pitch_number"],ascending=False)
            df=df.drop_duplicates(["game_pk","at_bat_number","pitch_number"]).head(n*a.candidate_multiplier)
            for _,r in df.iterrows():
                g,b,q=(int(r[x]) for x in ["game_pk","at_bat_number","pitch_number"])
                row={"player_id":i,"kind":k,"clip_id":f"{g}-{b}-{q}","game_pk":g,"at_bat_number":b,"pitch_number":q,"game_date":str(r.game_date)[:10]}
                for key in ["pitch_type","release_speed","release_spin_rate","release_pos_x","release_pos_z","release_extension","arm_angle","launch_speed","launch_angle","bat_speed","swing_length","events"]:
                    row[key]=None if key not in r or pd.isna(r[key]) else r[key]
                rows.append(row)
            time.sleep(2)
        fields=["player_id","kind","clip_id","game_pk","at_bat_number","pitch_number","game_date","pitch_type","release_speed","release_spin_rate","release_pos_x","release_pos_z","release_extension","arm_angle","launch_speed","launch_angle","bat_speed","swing_length","events"]
        with candidates.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
        print(f"Collected {len(rows)} candidates: {candidates}")
    if a.collect_only or not a.approved:
        print("Next: provide approved CSV with player_id,kind,clip_id,url,source,authorized (yes).")
        return
    if not a.approved.is_file():
        p.error(f"Approved CSV not found: {a.approved}. Run resolve_video_urls.py to generate review links first.")
    import requests
    with candidates.open(encoding="utf-8") as f:
        records={(r["player_id"],r["kind"],r["clip_id"]):r for r in csv.DictReader(f)}
    with a.approved.open(encoding="utf-8") as f:
        approved=list(csv.DictReader(f))
    if not any(r.get("authorized","").lower()=="yes" and r.get("url") for r in approved):
        p.error("No authorized video URLs in CSV; review links alone are not downloadable video URLs.")
    report=[]
    manifest=ROOT/"src/data/motion_manifest.json"
    for i,k,n in targets:
        done=0
        seen=set()
        for r in approved:
            key=(str(i),k,r.get("clip_id",""))
            if (r.get("player_id"),r.get("kind"))!=key[:2] or key not in records or key in seen or done>=n:
                continue
            seen.add(key)
            url=r.get("url","")
            if r.get("authorized","").lower()!="yes" or not r.get("source") or urlparse(url).scheme!="https":
                continue
            clip=key[2]
            dest=ROOT/"videos"/k/f"{i}-{clip}.mp4"
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix(".part")
            try:
                existing=json.loads(manifest.read_text())
                motion_url=f"/motion/{i}-{k}-{clip}.json"
                if not any(x.get("url")==motion_url for x in existing):
                    if not dest.exists():
                        with requests.get(url,stream=True,timeout=(15,60)) as response:
                            response.raise_for_status()
                            if not response.headers.get("Content-Type","").lower().startswith(("video/","application/octet-stream")):
                                raise ValueError("Not a video response")
                            size=0
                            with tmp.open("wb") as f:
                                for chunk in response.iter_content(65536):
                                    size+=len(chunk)
                                    if size>200*1024*1024:
                                        raise ValueError("Video exceeds 200 MiB")
                                    f.write(chunk)
                            if not size:
                                raise ValueError("Empty video")
                        tmp.replace(dest)
                    subprocess.run([sys.executable,str(ROOT/"data-pipeline/extract_player_motion.py"),str(dest),"--model",str(a.model),"--player-id",str(i),"--kind",k,"--season",str(a.season),"--label",records[key]["game_date"]+" "+clip,"--clip-id",clip,"--source",r["source"]],check=True)
                done+=1
                report.append(dict(records[key],status="analyzed"))
            except Exception as e:
                report.append(dict(records[key],status="failed",error=str(e)))
            finally:
                tmp.unlink(missing_ok=True)
            time.sleep(2)
        print(f"{i} {k}: {done}/{n}")
    (work/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
