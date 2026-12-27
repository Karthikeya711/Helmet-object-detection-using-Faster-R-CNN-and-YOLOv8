"""Same 200 site photos under simulated camera problems."""
import sys
from scoring import *
k = sys.argv[1]; m = RCNN(score=.001, max_det=300) if k == "rcnn" else YOLOv8()
r = np.random.default_rng(1); I = [i for i in ids("test") if scene(i) == "site"]; I = [str(x) for x in r.choice(I, 200, replace=False)]
def norm(x):  # common starting point: long side 1280 at most
    s = 1280 / max(x.shape[:2]); return cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else x
def dark(x): y = 255 * (x / 255.) ** 2.2 * .35; return np.clip(y + np.random.default_rng(0).normal(0, 6, x.shape), 0, 255).astype(np.uint8)
def motion(x): n = max(3, max(x.shape[:2]) // 80) | 1; K = np.zeros((n, n)); K[n // 2] = 1 / n; return cv2.filter2D(x, -1, K)
def lowres(x): h, w = x.shape[:2]; s = 320 / max(h, w); return cv2.resize(cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (w, h))
def jpeg(x): return cv2.imdecode(cv2.imencode(".jpg", x, [1, 10])[1], 1)
def fog(x): return (x * .4 + 255 * .6 * .85).clip(0, 255).astype(np.uint8)
C = dict(clean=lambda x: x, dark=dark, motion=motion, lowres=lowres, jpeg=jpeg, fog=fog); out = {}; im = {}
for i in I: a = load(i); im[i] = (a.shape[:2], norm(a))
for c, f in C.items():
    D = {}
    for i in I:
        (h, w), x = im[i]; p = m(f(x)).astype(float); p[:, :4] *= w / x.shape[1]; D[i] = ((h, w), p)
    G = gts(D); M = np.zeros((3, 3), int)
    for i in I:
        for a, b in match(D[i][1][D[i][1][:, 4] >= .5], G[i]): M[a, b] += 1
    out[c] = dict(ap=ap(evaluate(D, G, I)), cm=M.tolist()); print(k, c, out[c], flush=True)
json.dump(out, open(DATA / f"robust_{k}.json", "w"))
