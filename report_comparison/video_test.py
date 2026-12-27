"""Simulated clips: how many heads are found per frame, and how often a tracked head flips between found and lost."""
import sys
from scoring import *; from clips import clip
k = sys.argv[1]; m = RCNN() if k == "rcnn" else YOLOv8(score=.05)
r = np.random.default_rng(3); I = []
for i in r.permutation([i for i in ids("test") if scene(i) == "site"]):
    h, w = load(str(i)).shape[:2]; g = truth(str(i), w, h)
    if w >= 700 and w > h and 2 <= len(g) <= 25: I.append(str(i))
    if len(I) == 14: break
R = {}
for t in (.3, .5): R[t] = dict(seen=0, tot=0, flips=0, trans=0, fp=0, frames=0, hseen=0, htot=0)
for i in I:
    F = clip(i); P = [m(f) for f, _ in F]
    for t in R:
        prev = None; q = R[t]
        for (f, b), p in zip(F, P):
            H, W = f.shape[:2]; p = p[p[:, 4] >= t]; q["frames"] += 1
            full = (b[:, 0] >= 0) & (b[:, 1] >= 0) & (b[:, 2] <= W) & (b[:, 3] <= H); ok = np.zeros(len(b), bool)
            for j, g in enumerate(b):
                c = p[p[:, 5] == g[4]]
                if full[j] and len(c):
                    v = np.clip(np.minimum(c[:, 2], g[2]) - np.maximum(c[:, 0], g[0]), 0, None) * np.clip(np.minimum(c[:, 3], g[3]) - np.maximum(c[:, 1], g[1]), 0, None)
                    ok[j] = (v / ((c[:, 2]-c[:, 0])*(c[:, 3]-c[:, 1]) + (g[2]-g[0])*(g[3]-g[1]) - v)).max() >= .5
            q["tot"] += int(full.sum()); q["seen"] += int(ok[full].sum())
            if prev is not None: z = full & prev[0]; q["trans"] += int(z.sum()); q["flips"] += int((ok != prev[1])[z].sum())
            prev = (full, ok)
json.dump(dict(ids=I, res=R), open(DATA / f"video_{k}.json", "w")); print(k, I, R)
