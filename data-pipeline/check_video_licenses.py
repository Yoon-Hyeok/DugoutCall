import csv
import os
from collections import Counter
from datetime import datetime, timezone
import requests
from search_motion_videos import OUT

FIELDS = ["license", "embeddable", "privacy_status", "duration", "definition",
          "license_checked_at", "permission_status", "permission_evidence"]

def main():
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        raise SystemExit("Set YOUTUBE_API_KEY")
    with OUT.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(dict.fromkeys(reader.fieldnames + FIELDS))
        rows = list(reader)
    ids = sorted({r["video_id"] for r in rows if r["video_id"]})
    metadata = {}
    with requests.Session() as session:
        for i in range(0, len(ids), 50):
            try:
                response = session.get("https://www.googleapis.com/youtube/v3/videos",
                    params={"key": key, "part": "status,contentDetails",
                            "id": ",".join(ids[i:i+50])}, timeout=30)
            except requests.RequestException:
                raise SystemExit("Network failure; CSV unchanged")
            if not response.ok:
                raise SystemExit(f"API HTTP {response.status_code}; CSV unchanged")
            metadata.update({v["id"]: v for v in response.json().get("items", [])})
            print(f"Checked {min(i+50,len(ids))}/{len(ids)} IDs")
    now = datetime.now(timezone.utc).isoformat()
    for row in rows:
        video = metadata.get(row["video_id"], {})
        status = video.get("status", {})
        details = video.get("contentDetails", {})
        license = status.get("license", "unknown")
        classification = {"creativeCommon":"cc_review", "youtube":"permission_required"}.get(license,"unavailable_review")
        row.update(license=license, embeddable=status.get("embeddable",""),
                   privacy_status=status.get("privacyStatus",""),
                   duration=details.get("duration",""), definition=details.get("definition",""),
                   license_checked_at=now, permission_status=classification)
        row.setdefault("permission_evidence","")
    tmp = OUT.with_suffix(".license.tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(OUT)
    print("Candidate rows:",len(rows),"Unique IDs:",len(ids))
    print("License counts:",dict(Counter(r["license"] for r in rows)))
    print("Authorization unchanged; CC does not establish download or analysis permission.")

if __name__ == "__main__":
    main()
