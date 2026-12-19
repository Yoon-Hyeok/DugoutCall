import argparse
import json
from pathlib import Path
import requests

TARGETS = Path(__file__).with_name("motion_targets.json")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--player-id", type=int, required=True)
    p.add_argument("--kind", choices=["hitting", "pitching", "both"], required=True)
    p.add_argument("--target", type=int, default=10)
    a = p.parse_args()
    if a.player_id <= 0 or a.target <= 0:
        p.error("ID and target must be positive")
    r = requests.get(f"https://statsapi.mlb.com/api/v1/people/{a.player_id}", timeout=30)
    r.raise_for_status()
    person = next((x for x in r.json().get("people", []) if x.get("id") == a.player_id), None)
    if not person:
        p.error("Player not found")
    rows = json.loads(TARGETS.read_text())
    row = next((x for x in rows if x["player_id"] == a.player_id), None)
    kinds = ["hitting", "pitching"] if a.kind == "both" else [a.kind]
    if row is None:
        row = {"player_id": a.player_id, "kinds": []}
        rows.append(row)
    row.update(name=person["fullName"], kinds=sorted(set(row["kinds"] + kinds)),
               target_per_kind=a.target, enabled=True)
    tmp = TARGETS.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(TARGETS)
    print(json.dumps(row, ensure_ascii=False))

if __name__ == "__main__":
    main()
