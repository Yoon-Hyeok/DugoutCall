"""Discover Archive items for manual review; metadata is not authorization."""
import argparse
import csv
import json
import time
from urllib.parse import quote
import requests
from search_motion_videos import TARGETS, OUT
from filter_motion_candidates import evaluate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--player-id",type=int)
    p.add_argument("--kind",choices=["hitting","pitching"])
    p.add_argument("--limit",type=int,default=20)
    a=p.parse_args()
    if not 1<=a.limit<=50:
        p.error("--limit must be 1–50")
    dest=OUT.with_name("archive-candidates.csv")
    fields=["player_id","name","kind","identifier","title","review_url","license","description","relevance_score","relevance_status","name_hint","action_hint","side_hint","authorized","local_path","notes"]
    rows={}
    if dest.exists():
        with dest.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                rows[(r["player_id"],r["kind"],r["identifier"])]=r
    failures=[]
    with requests.Session() as s:
        for player in json.loads(TARGETS.read_text()):
            if not player.get("enabled") or (a.player_id is not None and player["player_id"]!=a.player_id):
                continue
            kinds=[k for k in player["kinds"] if not a.kind or k==a.kind]
            if not kinds:
                continue
            name=player["name"].replace('"','')
            q=f'mediatype:movies AND (title:"{name}" OR subject:"{name}" OR description:"{name}")'
            docs=None
            for attempt in range(3):
                try:
                    r=s.get("https://archive.org/advancedsearch.php",params={"q":q,"fl[]":["identifier","title","licenseurl","description"],"rows":a.limit,"page":1,"output":"json"},timeout=40)
                    r.raise_for_status()
                    docs=r.json()["response"]["docs"]
                    break
                except (requests.RequestException,ValueError,KeyError) as e:
                    reason=type(e).__name__
                    if attempt<2: time.sleep(10*2**attempt)
            if docs is None:
                failures.append({"player_id":player["player_id"],"reason":reason})
                continue
            for kind in kinds:
                for d in docs:
                    ident=str(d.get("identifier",""))
                    if not ident: continue
                    key=(str(player["player_id"]),kind,ident)
                    if key in rows: continue
                    def val(k):
                        v=d.get(k,"")
                        return "; ".join(map(str,v)) if isinstance(v,list) else str(v or "")
                    row=dict(player_id=key[0],name=name,kind=kind,identifier=ident,title=val("title"),review_url="https://archive.org/details/"+quote(ident,safe=""),license=val("licenseurl"),description=val("description"),authorized="no",local_path="",notes="")
                    row.update(evaluate(row,player))
                    rows[key]=row
                print(name,kind,len(docs),"items")
            time.sleep(3)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows.values())
    tmp.replace(dest)
    dest.with_name("archive-failures.json").write_text(json.dumps(failures,indent=2))
    print("Saved",len(rows),"candidate rows; failed searches:",len(failures))
    print("Item metadata only. Review actual footage, file access and rights.")

if __name__=="__main__":
    main()
