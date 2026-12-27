"""Paired image bootstrap of the mAP gap (R-CNN minus YOLO)."""
import sys
from scoring import *
s, seed, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
I = [i for i in ids("test") if s == "all" or scene(i) == s]; E = []
for k in ("rcnn", "yolo"): D = preds(k); E.append(evaluate(D, gts(D), I))
rng = np.random.default_rng(seed); out = []; base = [list(e.evalImgs) for e in E]; N = len(I)
for _ in range(reps):
    j = rng.integers(0, N, N); r = []
    for e, b in zip(E, base):
        e.evalImgs = [b[q] for q in j] + [b[N + q] for q in j]
        with contextlib.redirect_stdout(io.StringIO()): e.accumulate()
        a = ap(e); r.append([a["map"], a["ap50"], a["ap75"], a["hat"], a["person"]])
    out.append(r)
json.dump(out, open(DATA / f"boot_{s}_{seed}.json", "w")); print(s, seed, np.array(out).mean(0).round(2).tolist())
