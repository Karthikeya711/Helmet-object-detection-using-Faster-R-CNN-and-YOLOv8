"""HTTP routes. Model work lives in detectors.py, video.py and safety.py."""
import base64
import io
import mimetypes
import shutil
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import config, safety, video
from .detectors import DETECTORS, DEVICE, load_all

# Some Windows registries label .js as text/plain, which stops the browser running it.
mimetypes.add_type("text/javascript", ".js")

UPLOAD_DIR = Path(tempfile.mkdtemp(prefix="helmet_web_"))
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
videos = {}      # id -> {"path", "info", "session", "job"}
models_ready = threading.Event()


def _warm_up():
    load_all()
    models_ready.set()


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield
    for entry in videos.values():
        _halt(entry)
    shutil.rmtree(UPLOAD_DIR, ignore_errors=True)


app = FastAPI(title="Helmet Safety Inspector", lifespan=lifespan)


@app.get("/api/health")
def health():
    return {"ready": models_ready.is_set(), "device": DEVICE,
            "thresholds": config.THRESHOLDS, "compare_max_seconds": config.COMPARE_MAX_SECONDS}


# ---------------------------------------------------------------- images

def _read_image(upload):
    data = upload.file.read(config.MAX_IMAGE_BYTES + 1)
    if len(data) > config.MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image is larger than 20 MB.")
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:  # decoders fail in many ways, including blocked plugin DLLs
        raise HTTPException(400, "That file is not a readable image.")
    return image


@app.post("/api/images")
def analyze_image(file: UploadFile = File(...), compare: bool = False):
    image = _read_image(file)
    bgr = np.ascontiguousarray(np.array(image)[:, :, ::-1])

    scale = min(1.0, config.MAX_DISPLAY_SIDE / max(image.size))
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)

    results = []
    for key in (["rcnn", "yolo"] if compare else ["rcnn"]):
        detector = DETECTORS[key]
        detector.load()
        detections, ms = detector.detect(bgr)
        for det in detections:
            det["box"] = [round(v * scale, 1) for v in det["box"]]
        threshold = config.THRESHOLDS[key]
        results.append({
            "model": detector.name, "model_key": key, "threshold": threshold,
            "inference_ms": round(ms, 1), "raw": detections,
            **safety.image_report(detections, key, threshold),
        })
    return {
        "image": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(),
        "width": image.width, "height": image.height, "results": results,
    }


class Detection(BaseModel):
    box: list[float] = Field(min_length=4, max_length=4)
    score: float
    label: str


class ReportRequest(BaseModel):
    model_key: str
    threshold: float = Field(ge=config.SCORE_FLOOR, le=0.95)
    detections: list[Detection] = Field(max_length=config.MAX_DETECTIONS)


@app.post("/api/images/report")
def rebuild_report(body: ReportRequest):
    """Re-score existing detections when the confidence slider moves."""
    if body.model_key not in DETECTORS:
        raise HTTPException(400, "Unknown model.")
    detections = [d.model_dump() for d in body.detections]
    return safety.image_report(detections, body.model_key, body.threshold)


# ---------------------------------------------------------------- videos

def _halt(entry):
    for worker in (entry.get("session"), entry.get("job")):
        if worker:
            worker.stop.set()


def _entry(video_id):
    if video_id not in videos:
        raise HTTPException(404, "Video not found. Upload it again.")
    return videos[video_id]


@app.post("/api/videos")
def upload_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_TYPES:
        raise HTTPException(400, f"Use one of these video types: {', '.join(sorted(VIDEO_TYPES))}")
    video_id = uuid.uuid4().hex
    path = UPLOAD_DIR / f"{video_id}{suffix}"
    size = 0
    with path.open("wb") as out:
        while chunk := file.file.read(1 << 20):
            size += len(chunk)
            if size > config.MAX_VIDEO_BYTES:
                break
            out.write(chunk)
    if size > config.MAX_VIDEO_BYTES:
        path.unlink()
        raise HTTPException(413, "Video is larger than 500 MB.")
    info = video.probe(path)
    if info is None:
        path.unlink()
        raise HTTPException(400, "That video could not be decoded.")

    # Only the newest video is kept: this is a single-user tool.
    for old_id in list(videos):
        old = videos.pop(old_id)
        _halt(old)
        video.remove_file(old["path"])
    videos[video_id] = {"path": path, "info": info, "session": None, "job": None}
    return {"id": video_id, **info}


@app.post("/api/videos/{video_id}/live")
def start_live(video_id: str):
    entry = _entry(video_id)
    _halt(entry)
    entry["session"] = video.LiveSession(entry["path"], entry["info"], "yolo")
    return {"ok": True}


@app.get("/api/videos/{video_id}/stream")
def stream(video_id: str):
    session = _entry(video_id)["session"]
    if session is None:
        raise HTTPException(409, "Live detection has not been started.")
    return StreamingResponse(session.stream(),
                             media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/videos/{video_id}/live")
def live_status(video_id: str):
    session = _entry(video_id)["session"]
    if session is None:
        raise HTTPException(409, "Live detection has not been started.")
    return session.status()


@app.post("/api/videos/{video_id}/stop")
def stop_video(video_id: str):
    _halt(_entry(video_id))
    return {"ok": True}


@app.post("/api/videos/{video_id}/compare")
def start_compare(video_id: str):
    entry = _entry(video_id)
    _halt(entry)
    entry["job"] = video.CompareJob(entry["path"], entry["info"])
    return {"ok": True}


@app.get("/api/videos/{video_id}/compare")
def compare_status(video_id: str):
    job = _entry(video_id)["job"]
    if job is None:
        raise HTTPException(409, "No comparison has been started.")
    return job.status()


@app.get("/api/videos/{video_id}/compare/{model_key}/{number}")
def compare_frame(video_id: str, model_key: str, number: int):
    job = _entry(video_id)["job"]
    frames = job.frames.get(model_key) if job else None
    if not frames or not 0 <= number < len(frames):
        raise HTTPException(404, "Frame not found.")
    return Response(frames[number][1], media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=600"})


app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
