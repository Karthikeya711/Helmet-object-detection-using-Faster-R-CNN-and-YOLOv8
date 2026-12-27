"""Video processing: a live stream for one model, and a recorded run for comparison."""
import base64
import os
import threading
import time

import cv2

from . import config, safety
from .detectors import DETECTORS
from .tracking import Tracker

COLOURS = {"helmet": (94, 197, 34), "violation": (68, 68, 239), "uncertain": (11, 158, 245)}
TAGS = {"helmet": "Helmet", "violation": "No helmet", "uncertain": "Check"}
MAX_EVENTS = 60


def probe(path):
    """Return basic facts about a video, or None if OpenCV cannot read it."""
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not ok:
        return None
    fps = fps if 1 <= fps <= 240 else 30.0
    return {"fps": round(fps, 2), "duration": round(max(total, 1) / fps, 1),
            "width": frame.shape[1], "height": frame.shape[0]}


def _draw(frame, detections):
    scale = min(1.0, config.VIDEO_DISPLAY_WIDTH / frame.shape[1])
    out = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v * scale) for v in det["box"])
        colour = COLOURS[det["status"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        if det["status"] != "helmet":
            text = TAGS[det["status"]]
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            top = max(0, y1 - th - base - 4)
            cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + base + 4), colour, -1)
            cv2.putText(out, text, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _jpeg(image):
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])[1].tobytes()


def _snapshot(frame, box):
    x1, y1, x2, y2 = box
    pad = max(x2 - x1, y2 - y1)
    h, w = frame.shape[:2]
    crop = frame[max(0, int(y1 - pad)):min(h, int(y2 + pad)),
                 max(0, int(x1 - pad)):min(w, int(x2 + pad))]
    crop = cv2.resize(crop, (160, max(1, int(160 * crop.shape[0] / crop.shape[1]))))
    return "data:image/jpeg;base64," + base64.b64encode(_jpeg(crop)).decode()


class _Run:
    """One model working through a video at the pace the video plays."""

    def __init__(self, path, info, model_key, max_seconds=None):
        self.path, self.info, self.key = path, info, model_key
        self.detector = DETECTORS[model_key]
        self.limit = min(info["duration"], max_seconds) if max_seconds else info["duration"]
        self.tracker = Tracker()
        self.events, self.timeline = [], []
        self.stats = {"time": 0.0, "fps": 0.0, "inference_ms": 0.0, "processed": 0,
                      "skipped": 0, "helmets": 0, "violations": 0, "uncertain": 0}
        self._busy = 0.0

    def frames(self, stop, realtime):
        """Yield (video time, annotated frame). Frames the model is too slow for are skipped.

        realtime=True waits so output matches the video's own speed. Otherwise the same
        skipping is calculated from measured processing time without waiting.
        """
        cap = cv2.VideoCapture(str(self.path))
        source_fps = self.info["fps"]
        last_frame = max(1, int(self.limit * source_fps))
        index, clock, started = -1, 0.0, time.perf_counter()
        try:
            while not stop.is_set():
                begin = time.perf_counter()
                now = begin - started if realtime else clock
                target = max(index + 1, int(now * source_fps))
                if target >= last_frame:
                    break
                while index < target - 1:       # discard frames we have no time for
                    if not cap.grab():
                        return
                    index += 1
                    self.stats["skipped"] += 1
                ok, frame = cap.read()
                if not ok:
                    break
                index += 1
                t = index / source_fps
                image = self._process(frame, t)
                spent = time.perf_counter() - begin
                self._record(t, spent)
                yield t, image

                clock = max(clock + spent, (index + 1) / source_fps)
                if realtime:
                    wait = (index + 1) / source_fps - (time.perf_counter() - started)
                    if wait > 0:
                        stop.wait(wait)
        finally:
            cap.release()

    def _process(self, frame, t):
        raw, ms = self.detector.detect(frame)
        shown = safety.classify(raw, config.THRESHOLDS[self.key], config.UNCERTAIN_FLOOR[self.key])
        counted = [d for d in shown if d["status"] != "uncertain"]
        for _track, det in self.tracker.update(counted, t):
            if len(self.events) < MAX_EVENTS:
                self.events.append({"time": round(t, 1), "image": _snapshot(frame, det["box"])})
        self.stats["inference_ms"] = round(ms, 1)
        for status, field in (("helmet", "helmets"), ("violation", "violations"),
                              ("uncertain", "uncertain")):
            self.stats[field] = sum(d["status"] == status for d in shown)
        return _draw(frame, shown)

    def _record(self, t, spent):
        self._busy += spent
        self.stats["processed"] += 1
        self.stats["time"] = round(t, 2)
        self.stats["fps"] = round(self.stats["processed"] / self._busy, 1)
        if not self.timeline or t - self.timeline[-1]["t"] >= 0.5:
            self.timeline.append({"t": round(t, 1), "helmets": self.stats["helmets"],
                                  "violations": self.stats["violations"]})

    def summary(self):
        helmets, violations = self.tracker.counts()
        return {
            "model": self.detector.name, "model_key": self.key,
            "threshold": config.THRESHOLDS[self.key], "stats": dict(self.stats),
            "report": safety.video_report(helmets, violations, self.stats["time"]),
            "events": list(self.events), "timeline": list(self.timeline),
        }


class LiveSession:
    """Runs one model in a background thread and keeps the newest frame for streaming."""

    def __init__(self, path, info, model_key="yolo"):
        self.run = _Run(path, info, model_key)
        self.stop = threading.Event()
        self.state, self.error = "starting", None
        self._frame, self._number = None, 0
        self._new_frame = threading.Condition()
        self._thread = None

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()

    def _work(self):
        try:
            self.run.detector.load()
            self.state = "running"
            for _t, image in self.run.frames(self.stop, realtime=True):
                data = _jpeg(image)
                with self._new_frame:
                    self._frame, self._number = data, self._number + 1
                    self._new_frame.notify_all()
            self.state = "done"
        except Exception as exc:  # surfaced to the page through status()
            self.state, self.error = "error", str(exc)
        with self._new_frame:
            self._new_frame.notify_all()

    def stream(self):
        """multipart/x-mixed-replace body: the browser shows it in an <img> tag."""
        self.start()
        seen = 0
        while True:
            with self._new_frame:
                self._new_frame.wait_for(
                    lambda: self._number != seen or self.state in ("done", "error"), timeout=1)
                data, number = self._frame, self._number
            if number != seen:
                seen = number
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
            elif self.state in ("done", "error"):
                return

    def status(self):
        return {"state": self.state, "error": self.error,
                "progress": min(1.0, self.run.stats["time"] / self.run.limit),
                **self.run.summary()}


class CompareJob:
    """Runs both models one after the other, so neither slows the other down."""

    def __init__(self, path, info):
        self.info = info
        self.runs = [_Run(path, info, key, config.COMPARE_MAX_SECONDS) for key in ("yolo", "rcnn")]
        self.frames = {run.key: [] for run in self.runs}     # [(time, jpeg), ...]
        self.stop = threading.Event()
        self.state, self.error, self.stage, self.progress = "running", None, "Loading models", 0.0
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        try:
            for position, run in enumerate(self.runs):
                run.detector.load()
                self.stage = f"Running {run.detector.name}"
                for t, image in run.frames(self.stop, realtime=False):
                    self.frames[run.key].append((round(t, 3), _jpeg(image)))
                    self.progress = (position + min(1.0, t / run.limit)) / len(self.runs)
            if not self.stop.is_set():
                self.state, self.progress = "done", 1.0
        except Exception as exc:
            self.state, self.error = "error", str(exc)

    def status(self):
        result = {"state": self.state, "error": self.error, "stage": self.stage,
                  "progress": round(self.progress, 3)}
        if self.state == "done":
            result["duration"] = round(self.runs[0].limit, 2)
            result["truncated"] = self.info["duration"] > config.COMPARE_MAX_SECONDS
            result["models"] = [
                {**run.summary(), "frame_times": [t for t, _ in self.frames[run.key]]}
                for run in self.runs]
        return result


def remove_file(path):
    try:
        os.remove(path)
    except OSError:
        pass        # still open in a stopping thread; the temp folder is removed on exit
