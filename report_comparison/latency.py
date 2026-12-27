"""Latency, run on its own. Per-image wall time from decoded frame to boxes in CPU memory."""
import json, time, tempfile, torch
from common import *
from clips import clip
I = [i for i in ids("test") if not i.startswith("Part")]; r = np.random.default_rng(0); ims = [load(i) for i in r.choice(I, 100, replace=False)]
R = {"gpu": torch.cuda.get_device_name(0)}
def q(t): t = np.array(t) * 1e3; return dict(mean=t.mean(), p50=np.percentile(t, 50), p95=np.percentile(t, 95), fps=1e3 / t.mean())
def run(m, X, warm=10):
    for x in X[:warm]: m(x)
    T = []
    for x in X: s = time.perf_counter(); m(x); T.append(time.perf_counter() - s)
    return q(T)
F = [f for f, _ in clip("000002" if "000002" in I else I[0], 60)]
vid = str(Path(tempfile.gettempdir()) / "bench720.mp4"); v = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720)); [v.write(f) for f in F]; v.release()
def video(m):
    for f in F[:5]: m(f)
    c = cv2.VideoCapture(vid); n = 0; s = time.perf_counter()
    while True:
        ok, f = c.read()
        if not ok: break
        for b in m(f, .5): cv2.rectangle(f, tuple(map(int, b[:2])), tuple(map(int, b[2:4])), (0, 220, 0), 2)
        n += 1
    return n / (time.perf_counter() - s)
for k, C in (("rcnn", RCNN), ("yolo", YOLOv8)):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = C(score=.05) if k == "rcnn" else C(score=.25)
    a = run(m, ims); b = run(m, ims, 0); a["repeat_mean"] = b["mean"]
    R[k] = dict(gpu=a, frame720=run(m, F), video720_fps=video(m), vram_mb=torch.cuda.max_memory_allocated() / 2**20)
    if k == "rcnn":
        def amp(x):
            with torch.autocast("cuda", torch.float16): return m(x)
        R[k]["gpu_fp16"] = run(amp, ims); R[k]["params"] = sum(p.numel() for p in m.m.parameters())
    else: R[k]["params"] = sum(p.numel() for p in m.m.model.parameters())
    del m
    c = C("cpu"); R[k]["cpu"] = run(c, ims[:12], 1); del c
    print(k, json.dumps(R[k], default=float), flush=True)
json.dump(R, open(DATA / "latency.json", "w"), default=float)
