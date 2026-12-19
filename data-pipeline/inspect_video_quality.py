"""Inspect local authorized videos; pose coverage is not identity or camera-angle verification."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "motion-work" / "sideview"

def inspect(path, model):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or total <= 0:
            raise ValueError("Invalid video metadata")
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=1)
        checked = detected = visible = 0
        joints = [0,11,12,13,14,15,16,23,24,25,26,27,28]
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as pose:
            for index in sorted(set(round(i*(total-1)/59) for i in range(60))):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if not ok:
                    continue
                checked += 1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not result.pose_landmarks:
                    continue
                detected += 1
                points = result.pose_landmarks[0]
                if all(points[j].visibility >= .5 and 0 <= points[j].x <= 1 and 0 <= points[j].y <= 1 for j in joints):
                    visible += 1
        if not checked:
            raise ValueError("No readable sample frames")
        return dict(fps=fps, width=width, height=height, total_frames=total,
                    sampled_frames=checked, pose_detected_ratio=detected/checked,
                    visible_joint_ratio=visible/checked,
                    camera_angle="unverified", identity="unverified")
    finally:
        cap.release()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--player-id", type=int)
    p.add_argument("--kind", choices=["hitting","pitching"])
    p.add_argument("--model", type=Path, default=ROOT/"models/pose_landmarker_heavy.task")
    a = p.parse_args()
    if not a.model.is_file():
        p.error("Model file missing")
    with (WORK/"candidates.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    report = []
    for row in rows:
        if a.player_id is not None and int(row["player_id"]) != a.player_id:
            continue
        if a.kind and row["kind"] != a.kind:
            continue
        if row.get("authorized","").strip().lower() != "yes" or not row.get("local_path","").strip():
            continue
        path = Path(row["local_path"]).expanduser()
        if not path.is_absolute():
            path = ROOT/path
        entry = {k:row[k] for k in ("player_id","kind","video_id","review_url")}
        try:
            entry.update(inspect(path,a.model), status="inspected")
        except Exception as e:
            entry.update(status="failed", error=str(e))
        report.append(entry)
        print(json.dumps(entry, ensure_ascii=False))
    out = WORK/"quality-report.json"
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(f"Inspected {len(report)} authorized local candidates: {out}")

if __name__ == "__main__":
    main()
