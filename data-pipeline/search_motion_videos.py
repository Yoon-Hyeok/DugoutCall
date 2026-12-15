"""Metadata discovery only. No video download or permission inference."""
import argparse
import csv
import json
import os
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
TARGETS = Path(__file__).with_name("motion_targets.json")
OUT = ROOT / "motion-work" / "sideview" / "candidates.csv"
FIELDS = ["player_id", "name", "kind", "video_id", "title", "channel",
          "published", "review_url", "score", "authorized", "local_path", "notes"]

def queries(name, kind):
    terms = (["swing slow motion", "batting side view", "batting practice side view"]
             if kind == "hitting" else
             ["pitching slow motion side view", "bullpen side view", "pitching first base side view"])
    return [f"{name} {term}" for term in terms]

def score(title, description):
    s = (title + " " + description).lower()
    return (30 * any(t in s for t in ["side view", "side angle", "first base", "third base", "1st base", "3rd base"])
            + 25 * any(t in s for t in ["slow motion", "slow-mo", "high speed"])
            + 15 * any(t in s for t in ["bullpen", "batting practice", "mechanics"])
            - 20 * any(t in s for t in ["highlights", "compilation"]))

def save(rows):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(FIELDS + [k for row in rows.values() for k in row])))
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda x: (int(x["player_id"]), x["kind"], -int(x["score"]))))
    tmp.replace(OUT)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--player-id", type=int)
    p.add_argument("--kind", choices=["hitting", "pitching"])
    p.add_argument("--per-query", type=int, default=15)
    p.add_argument("--license", choices=["any", "creativeCommon", "youtube"], default="any")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not 1 <= a.per_query <= 50:
        p.error("--per-query must be 1–50")
    jobs = [(r, k, q) for r in json.loads(TARGETS.read_text()) if r.get("enabled")
            and (a.player_id is None or r["player_id"] == a.player_id)
            for k in r["kinds"] if a.kind is None or k == a.kind
            for q in queries(r["name"], k)]
    if not jobs:
        p.error("No matching targets")
    print(f"{len(jobs)} search requests; estimated search quota: {len(jobs)*100} units")
    if a.dry_run:
        for _, _, q in jobs:
            print(q)
        return
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        p.error("Set YOUTUBE_API_KEY")
    rows = {}
    if OUT.exists():
        with OUT.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rows[(row["player_id"], row["kind"], row["video_id"])] = row
    with requests.Session() as session:
        for player, kind, q in jobs:
            try:
                r = session.get("https://www.googleapis.com/youtube/v3/search",
                    params=dict(key=key, part="snippet", type="video", q=q,
                                maxResults=a.per_query, **({"videoLicense": a.license} if a.license != "any" else {})), timeout=30)
            except requests.RequestException:
                raise SystemExit("YouTube request failed; previous results preserved")
            if not r.ok:
                raise SystemExit(f"YouTube API HTTP {r.status_code}; check key/quota; previous results preserved")
            for item in r.json().get("items", []):
                vid = item.get("id", {}).get("videoId")
                if not vid:
                    continue
                s = item["snippet"]
                pid = str(player["player_id"])
                ident = (pid, kind, vid)
                if ident in rows:
                    continue
                rows[ident] = dict(player_id=pid, name=player["name"], kind=kind,
                    video_id=vid, title=s["title"], channel=s["channelTitle"],
                    published=s["publishedAt"], review_url=f"https://www.youtube.com/watch?v={vid}",
                    score=score(s["title"], s.get("description", "")),
                    authorized="no", local_path="", notes="")
            save(rows)
            print(f"Completed: {q}")
    print(f"Saved {len(rows)} unique player/kind/video candidates to {OUT}")
    print("Scores are metadata hints, not verified camera angle or usage rights.")

if __name__ == "__main__":
    main()
