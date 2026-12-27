"""Second, independent GPU timing run on 720p frames, with GPU clock and temperature logged."""
import subprocess, json, time
from common import *
from clips import clip
F = [f for f, _ in clip("000002", 60)]; R = {}
for k, m in (("rcnn", RCNN()), ("yolo", YOLOv8(score=.25))):
    X = F * (2 if k == "rcnn" else 8)
    for f in F[:15]: m(f)
    p = subprocess.Popen("nvidia-smi --query-gpu=clocks.gr,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader -lms 1000", stdout=subprocess.PIPE, text=True)
    T = []
    for f in X: s = time.perf_counter(); m(f); T.append(time.perf_counter() - s)
    p.terminate(); g = p.stdout.read().split("\n")[1:-1]; t = np.array(T) * 1e3
    R[k] = dict(mean=t.mean(), p50=np.percentile(t, 50), p95=np.percentile(t, 95), fps=1e3 / t.mean(), gpu=g[:4]); print(k, R[k])
json.dump(R, open(DATA / "latency_repeat.json", "w"), default=float)
