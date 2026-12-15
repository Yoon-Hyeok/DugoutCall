import os
import tempfile
import threading
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/"models/pose_landmarker_heavy.task"
app=FastAPI(title="DugoutCall Motion Lab")
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],allow_methods=["GET","POST"],allow_headers=["*"])
LOCK=threading.Lock()
JOINTS=[0,11,12,13,14,15,16,23,24,25,26,27,28]

@app.get("/health")
def health():
    return {"model_ready":MODEL.is_file()}

@app.post("/motion/analyze")
def analyze(file: UploadFile=File(...), kind: str=Form(...), authorized: str=Form(...)):
    if authorized!="yes" or kind not in ("pitching","hitting"):
        raise HTTPException(400,"Confirm permission and select motion type.")
    suffix=Path(file.filename or "").suffix.lower()
    if suffix not in (".mp4",".mov",".webm"):
        raise HTTPException(400,"Use MP4, MOV or WEBM.")
    if not MODEL.is_file():
        raise HTTPException(503,"Pose model missing.")
    if not LOCK.acquire(blocking=False):
        raise HTTPException(429,"Analysis already running.")
    path=None
    cap=None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix,delete=False) as tmp:
            path=tmp.name
            size=0
            while chunk:=file.file.read(1024*1024):
                size+=len(chunk)
                if size>100*1024*1024:
                    raise HTTPException(413,"Maximum 100 MiB.")
                tmp.write(chunk)
        cap=cv2.VideoCapture(path)
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isfinite(fps) or fps<1 or fps>240 or total<2 or total/fps>20:
            raise HTTPException(422,"Use a readable clip of at most 20 seconds, 1–240 FPS.")
        options=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1)
        best=[]; current=[]; start=0; best_start=0; decoded=0
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            for i in range(min(total,4800)):
                ok,frame=cap.read()
                if not ok: break
                decoded+=1
                h,w=frame.shape[:2]
                if max(h,w)>1280:
                    scale=1280/max(h,w)
                    frame=cv2.resize(frame,(max(1,int(w*scale)),max(1,int(h*scale))))
                image=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                result=detector.detect_for_video(image,round(i*1000/fps))
                if result.pose_landmarks and result.pose_world_landmarks:
                    p=result.pose_landmarks[0]; world=result.pose_world_landmarks[0]
                    if all(p[j].visibility>=.5 and 0<=p[j].x<=1 and 0<=p[j].y<=1 for j in JOINTS):
                        points=np.array([[world[j].x,-world[j].y,-world[j].z] for j in JOINTS])
                        if np.isfinite(points).all():
                            points=np.insert(points,1,(points[1]+points[2])/2,axis=0)
                            if not current: start=i
                            current.append(points)
                            if len(current)>len(best): best=current.copy(); best_start=start
                            continue
                current=[]
        if len(best)<max(2,int(.3*fps)):
            raise HTTPException(422,"Reliable segment too short. Use a clear full-body single-person clip.")
        frames=np.array(best)
        frames[:,:,1]-=np.min(frames[:,12:14,1])
        return {"kind":kind,"fps":fps,"frames":frames.round(5).tolist(),"start_seconds":best_start/fps,"quality":{"retained_frames":len(best),"total_frames":decoded},"method":"MediaPipe monocular estimated 3D","source":"Local user upload; identity unverified"}
    finally:
        if cap is not None: cap.release()
        if path: Path(path).unlink(missing_ok=True)
        LOCK.release()
