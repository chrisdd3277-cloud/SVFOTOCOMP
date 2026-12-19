import os, uuid, shutil, subprocess, threading, time, re
from pathlib import Path
from typing import Optional
import cv2
import easyocr
from ultralytics import YOLO
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
for p in (UPLOADS, OUTPUTS): p.mkdir(parents=True, exist_ok=True)
MAX_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024**3)))
JOBS = {}
LOCK = threading.Lock()
app = FastAPI(title="SVFOTOCOMP", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

_model = None
_reader = None
def engines():
    global _model, _reader
    if _model is None:
        _model = YOLO(os.getenv("YOLO_MODEL", "yolo11n.pt"))
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _model, _reader

def ffmpeg(*args):
    exe = shutil.which("ffmpeg")
    if not exe: raise RuntimeError("FFmpeg kurulu değil.")
    subprocess.run([exe, *map(str,args)], check=True, capture_output=True, text=True)

def update(job_id, **values):
    with LOCK: JOBS[job_id].update(values)

def analyse(job_id, video_path, player_name, shirt_number):
    outdir = OUTPUTS / job_id
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        update(job_id, status="processing", progress=2, message="AI modelleri hazırlanıyor…")
        model, reader = engines()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened(): raise RuntimeError("Video açılamadı.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total / fps if total else 0
        if duration <= 0: raise RuntimeError("Video süresi okunamadı.")
        sample_every = max(1.0, float(os.getenv("SAMPLE_SECONDS", "2.0")))
        hits, idx = [], 0
        while True:
            t = idx * sample_every
            if t >= duration: break
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok: break
            # Detect people; OCR each detected person crop for the requested jersey number.
            pred = model.predict(frame, classes=[0], conf=0.35, verbose=False)[0]
            boxes = pred.boxes.xyxy.cpu().numpy().astype(int) if pred.boxes is not None else []
            matched = False
            for x1,y1,x2,y2 in boxes:
                x1=max(0,x1); y1=max(0,y1); x2=min(frame.shape[1],x2); y2=min(frame.shape[0],y2)
                if x2<=x1 or y2<=y1: continue
                crop=frame[y1:y2, x1:x2]
                # Upper-body region is more likely to contain the shirt number.
                upper=crop[:max(1,int(crop.shape[0]*0.68)), :]
                results=reader.readtext(upper, detail=0, paragraph=False,
                                        allowlist="0123456789")
                if any(re.search(rf"(?<!\d){re.escape(shirt_number)}(?!\d)", str(x)) for x in results):
                    matched=True; break
            if matched: hits.append(t)
            idx += 1
            progress = min(80, 5 + int(75 * min(t, duration) / duration))
            update(job_id, progress=progress, message=f"Maç taranıyor: {int(min(t,duration))}/{int(duration)} sn · {len(hits)} olası eşleşme")
        cap.release()
        if not hits:
            raise RuntimeError("Forma numarası okunamadı. Numara küçük, kapalı veya bulanık olabilir; farklı görüntü kalitesiyle tekrar dene.")
        # Merge nearby matches into intervals, with a short lead-in and tail.
        intervals=[]
        for t in hits:
            s=max(0,t-4); e=min(duration,t+5)
            if intervals and s <= intervals[-1][1] + 1:
                intervals[-1]=(intervals[-1][0], max(intervals[-1][1],e))
            else: intervals.append((s,e))
        clips=[]
        for i,(s,e) in enumerate(intervals):
            clip=outdir/f"clip_{i:03d}.mp4"
            ffmpeg("-y","-ss",s,"-i",video_path,"-t",e-s,"-an","-vf","scale=trunc(iw/2)*2:trunc(ih/2)*2",
                   "-c:v","libx264","-preset","veryfast","-crf","23","-pix_fmt","yuv420p",clip)
            clips.append(clip)
            update(job_id, progress=80+int(15*(i+1)/len(intervals)), message=f"COMP hazırlanıyor: {i+1}/{len(intervals)} klip")
        listing=outdir/"concat.txt"
        listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in clips), encoding="utf-8")
        result=outdir/"SVFOTOCOMP.mp4"
        ffmpeg("-y","-f","concat","-safe","0","-i",listing,"-c","copy","-movflags","+faststart",result)
        update(job_id,status="done",progress=100,message=f"{len(intervals)} klip birleştirildi.",download_url=f"/api/jobs/{job_id}/download",
               player_name=player_name, shirt_number=shirt_number, matches=len(hits))
    except Exception as e:
        update(job_id,status="error",message=str(e),progress=100)
    finally:
        # Keep generated result; remove original upload to limit disk use.
        try: Path(video_path).unlink(missing_ok=True)
        except Exception: pass

@app.get("/")
def root(): return {"name":"SVFOTOCOMP API","status":"running","version":"1.0.0"}
@app.get("/health")
def health():
    return {"ok":True,"ffmpeg":bool(shutil.which("ffmpeg")),"model_loaded":_model is not None}

@app.post("/api/jobs")
async def create_job(background_tasks: BackgroundTasks, video: UploadFile=File(...),
                     player_name: str=Form(...), shirt_number: str=Form(...),
                     team_name: str=Form("")):
    name=player_name.strip()
    if not name: raise HTTPException(400,"Futbolcu adı gerekli.")
    if not shirt_number.isdigit() or not 0 <= int(shirt_number) <= 99:
        raise HTTPException(400,"Forma numarası 0-99 arasında olmalı.")
    suffix=Path(video.filename or "match.mp4").suffix.lower()
    if suffix not in {".mp4",".mov",".mkv",".avi",".webm"}: raise HTTPException(400,"Desteklenmeyen video formatı.")
    job_id=uuid.uuid4().hex
    target=UPLOADS/f"{job_id}{suffix}"
    size=0
    try:
        with target.open("wb") as f:
            while True:
                chunk=await video.read(1024*1024)
                if not chunk: break
                size += len(chunk)
                if size > MAX_BYTES: raise HTTPException(413,"Sunucu yükleme sınırını aşıyor.")
                f.write(chunk)
    except Exception:
        target.unlink(missing_ok=True); raise
    finally: await video.close()
    with LOCK:
        JOBS[job_id]={"job_id":job_id,"status":"queued","progress":0,"message":"İş kuyruğa alındı.","player_name":name,"shirt_number":int(shirt_number),"team_name":team_name.strip()}
    background_tasks.add_task(analyse,job_id,str(target),name,shirt_number)
    return {"ok":True,"job_id":job_id}

@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with LOCK: job=JOBS.get(job_id)
    if not job: raise HTTPException(404,"İş bulunamadı veya sunucu yeniden başlatıldı.")
    return job

@app.get("/api/jobs/{job_id}/download")
def download(job_id: str):
    path=OUTPUTS/job_id/"SVFOTOCOMP.mp4"
    if not path.exists(): raise HTTPException(404,"COMP henüz hazır değil.")
    return FileResponse(path,media_type="video/mp4",filename="SVFOTOCOMP.mp4")
