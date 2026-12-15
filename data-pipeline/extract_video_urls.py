"""Inspect public video-page metadata for direct MP4 candidates; never grant authorization."""
import argparse
import csv
import json
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse
import requests

ROOT=Path(__file__).resolve().parents[1]

class Metadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls=set()
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        values=[]
        if tag=="meta" and a.get("property","") in ("og:video","og:video:url","og:video:secure_url"):
            values.append(a.get("content",""))
        if tag in ("video","source"):
            values.append(a.get("src",""))
        for v in values:
            u=urlparse(v)
            if u.scheme=="https" and u.path.lower().endswith(".mp4"):
                self.urls.add(v)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--season",type=int,default=2026)
    p.add_argument("--limit",type=int,default=5)
    a=p.parse_args()
    if a.limit<0:
        p.error("Limit must be nonnegative")
    work=ROOT/"motion-work"/str(a.season)
    with (work/"video-review.csv").open(encoding="utf-8") as f:
        rows=[r for r in csv.DictReader(f) if r["status"]=="matched_play_id"]
    if a.limit:
        rows=rows[:a.limit]
    output=work/"video-url-candidates.csv"
    fields=["player_id","kind","clip_id","play_id","review_url","url","source","authorized","status","error"]
    with requests.Session() as s, output.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for r in rows:
            out={k:r[k] for k in fields[:5]}
            out.update(source=r["review_url"],authorized="no")
            try:
                u=urlparse(r["review_url"])
                if u.scheme!="https" or u.hostname!="baseballsavant.mlb.com":
                    raise ValueError("Unexpected review host")
                response=s.get(r["review_url"],timeout=30)
                response.raise_for_status()
                parser=Metadata()
                parser.feed(response.text)
                if len(parser.urls)==1:
                    out.update(url=next(iter(parser.urls)),status="metadata_candidate")
                elif parser.urls:
                    out.update(status="ambiguous",error="Multiple MP4 candidates; manual identity check required")
                else:
                    out.update(status="not_exposed",error="No direct MP4 in public HTML metadata")
            except (requests.RequestException,ValueError) as e:
                out.update(status="failed",error=str(e))
            w.writerow(out)
            f.flush()
            time.sleep(2)
    print(f"Review {output}. Verify identity and download rights before setting authorized=yes.")
if __name__=="__main__":
    main()
