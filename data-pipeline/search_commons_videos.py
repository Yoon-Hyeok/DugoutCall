"""Discover public Commons file metadata, not automatic authorization."""
import argparse
import csv
import json
import os
import time
from pathlib import Path
import requests
from filter_motion_candidates import evaluate
from search_motion_videos import TARGETS, OUT

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--player-id",type=int)
    p.add_argument("--kind",choices=["hitting","pitching"])
    p.add_argument("--limit",type=int,default=20)
    p.add_argument("--retries",type=int,default=3)
    a=p.parse_args()
    if not 0<=a.retries<=5:
        p.error("--retries must be 0–5")
    if not 1<=a.limit<=50:
        p.error("--limit must be 1–50")
    targets=json.loads(TARGETS.read_text())
    dest=OUT.with_name("commons-candidates.csv")
    fields=["player_id","name","kind","page_id","title","review_url","original_url","mime","license","license_url","artist","credit","usage_terms","restrictions","relevance_score","relevance_status","name_hint","action_hint","side_hint","authorized","local_path","notes"]
    rows={}
    if dest.exists():
        with dest.open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                rows[(row["player_id"],row["kind"],row["page_id"])]=row
    failures=[]
    with requests.Session() as session:
        session.headers["User-Agent"]=os.getenv("COMMONS_USER_AGENT","DugoutCallMotionResearch/1.0 (https://github.com/Yoon-Hyeok/DugoutCall)")
        for player in targets:
            if not player.get("enabled") or (a.player_id is not None and player["player_id"]!=a.player_id):
                continue
            for kind in player["kinds"]:
                if a.kind and a.kind!=kind:
                    continue
                # Name-only search avoids losing files with sparse action metadata.
                query='"'+player["name"]+'" filetype:video'
                params=dict({
                    "action":"query","format":"json","generator":"search","gsrsearch":query,
                    "gsrnamespace":6,"gsrlimit":a.limit,"prop":"imageinfo",
                    "iiprop":"url|mime|extmetadata","maxlag":5})
                data=None
                reason=""
                for attempt in range(a.retries+1):
                    try:
                        r=session.get("https://commons.wikimedia.org/w/api.php",params=params,timeout=30)
                        if r.status_code in (429,500,502,503,504):
                            reason=f"HTTP {r.status_code}"
                        else:
                            r.raise_for_status()
                            payload=r.json()
                            error=payload.get("error")
                            if not error:
                                data=payload
                                break
                            reason=error.get("code","API error")
                            if reason not in ("cirrussearch-too-busy-error","maxlag","ratelimited"):
                                break
                    except (requests.ConnectionError,requests.Timeout):
                        reason="Connection failure or timeout"
                    except (requests.RequestException,ValueError) as exc:
                        reason=type(exc).__name__
                        break
                    if attempt<a.retries:
                        delay=10*2**attempt
                        print(f"{reason}; retry in {delay}s",flush=True)
                        time.sleep(delay)
                if data is None:
                    failures.append(dict(player_id=player["player_id"],kind=kind,reason=reason))
                    print(f"Skipped {player['name']} {kind}: {reason}")
                    time.sleep(3)
                    continue
                count=0
                for page in data.get("query",{}).get("pages",{}).values():
                    info=(page.get("imageinfo") or [{}])[0]
                    if not info.get("mime","").startswith("video/"):
                        continue
                    meta=info.get("extmetadata",{})
                    def val(k): return meta.get(k,{}).get("value","")
                    pid=str(player["player_id"])
                    pageid=str(page["pageid"])
                    ident=(pid,kind,pageid)
                    count+=1
                    if ident in rows:
                        continue
                    row=dict(player_id=pid,name=player["name"],kind=kind,page_id=pageid,
                        title=page["title"].removeprefix("File:").replace("_"," "),
                        review_url=info.get("descriptionurl",""),original_url=info.get("url",""),
                        mime=info["mime"],license=val("LicenseShortName"),license_url=val("LicenseUrl"),
                        artist=val("Artist"),credit=val("Credit"),usage_terms=val("UsageTerms"),
                        restrictions=val("Restrictions"),authorized="no",local_path="",notes="")
                    row.update(evaluate(row,player))
                    rows[ident]=row
                print(player["name"],kind,":",count,"video files")
                time.sleep(3)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows.values())
    tmp.replace(dest)
    dest.with_name("commons-failures.json").write_text(json.dumps(failures,indent=2)+"\n")
    print("Failed searches:",len(failures))
    print("Saved",len(rows),"candidate rows to",dest)
    print("Review file license, attribution, actual subject and action before use.")

if __name__=="__main__":
    main()
