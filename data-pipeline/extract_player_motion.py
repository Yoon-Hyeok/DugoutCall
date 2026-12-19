"""Convert an authorized, single-player video into DugoutCall motion JSON."""
import argparse
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
JOINTS = [0, None, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--player-id", required=True)
    p.add_argument("--kind", choices=["pitching", "hitting"], required=True)
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--clip-id", required=True)
    p.add_argument("--visibility", type=float, default=0.5)
    p.add_argument("--crop", nargs=4, type=int, metavar=("X","Y","W","H"))
    a = p.parse_args()
    if not re.fullmatch(r"[0-9]+", a.player_id) or not re.fullmatch(r"[A-Za-z0-9_-]+", a.clip_id):
        p.error("Invalid player or clip ID")
    if not 0 <= a.visibility <= 1:
        p.error("Visibility must be between 0 and 1")
    import cv2
    import mediapipe as mp
    import numpy as np
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or fps > 1000:
        cap.release()
        raise SystemExit("Cannot open video or invalid FPS")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(a.model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
    frames = []
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as model:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if a.crop:
                    x,y,w,h = a.crop
                    if min(x,y)<0 or min(w,h)<=0 or x+w>frame.shape[1] or y+h>frame.shape[0]:
                        raise ValueError("Crop outside video")
                    frame = frame[y:y+h,x:x+w]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb), round(len(frames)*1000/fps))
                if not result.pose_world_landmarks:
                    frames.append(None)
                    continue
                lm = result.pose_world_landmarks[0]
                ids = [i for i in JOINTS if i is not None]
                if any(lm[i].visibility is None or lm[i].visibility<a.visibility for i in ids):
                    frames.append(None)
                    continue
                pts = np.array([[lm[i].x,-lm[i].y,-lm[i].z] for i in ids])
                pts = np.insert(pts,1,(pts[1]+pts[2])/2,axis=0)
                frames.append(pts if np.isfinite(pts).all() else None)
    finally:
        cap.release()
    # Preserve frame timing: use longest contiguous reliable segment, never bridge gaps.
    runs = []
    start = None
    for i, f in enumerate(frames+[None]):
        if f is not None and start is None:
            start=i
        elif f is None and start is not None:
            runs.append((start,i))
            start=None
    if not runs:
        raise SystemExit("No reliable pose detected")
    lo,hi=max(runs,key=lambda r:r[1]-r[0])
    if hi-lo < max(2, round(fps*0.3)):
        raise SystemExit("Reliable segment too short; crop or choose a clearer clip")
    arr=np.stack(frames[lo:hi])
    # Fixed offset for the entire clip; hip-relative estimates cannot recover global translation.
    arr[:,:,1]-=np.min(arr[:,12:14,1])
    def angle(i,j,k):
        u=arr[:,i]-arr[:,j]; v=arr[:,k]-arr[:,j]
        den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        good=den>1e-8
        vals=np.degrees(np.arccos(np.clip(np.sum(u[good]*v[good],axis=1)/den[good],-1,1)))
        return {"min":round(float(vals.min()),1),"max":round(float(vals.max()),1)} if len(vals) else None
    name=f"{a.player_id}-{a.kind}-{a.clip_id}.json"
    out=ROOT/"public"/"motion"/name
    manifest=ROOT/"src"/"data"/"motion_manifest.json"
    rows=json.loads(manifest.read_text()) if manifest.exists() else []
    if not isinstance(rows,list):
        raise ValueError("Invalid manifest")
    url=f"/motion/{name}"
    if out.exists() or any(r.get("url")==url for r in rows):
        raise SystemExit("Clip already exists; choose a new clip ID")
    payload=dict(player_id=a.player_id,kind=a.kind,season=a.season,source=a.source,
        method="monocular_mediapipe_world_landmarks",fps=fps,frames=arr.round(5).tolist(),
        quality=dict(total_frames=len(frames),retained_frames=hi-lo,start_frame=lo,end_frame_exclusive=hi,visibility_threshold=a.visibility),
        metrics={k:angle(*v) for k,v in {"left_elbow":(2,4,6),"right_elbow":(3,5,7),"left_knee":(8,10,12),"right_knee":(9,11,13)}.items()})
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,allow_nan=False),encoding="utf-8")
    rows.append(dict(player_id=a.player_id,kind=a.kind,season=a.season,label=a.label,fps=fps,url=url,source=a.source))
    manifest.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Saved {out}: {hi-lo}/{len(frames)} frames; review identity and motion before publishing")

if __name__ == "__main__":
    main()
