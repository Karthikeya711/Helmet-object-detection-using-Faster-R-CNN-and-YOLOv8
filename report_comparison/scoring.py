"""One COCO evaluator for both models. Boxes are scaled to a 640 px long side, so size bands are in model-input pixels."""
import pickle, json, io, contextlib
from common import *
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
BANDS = {"all": [0, 1e10], "<10": [0, 100], "10-20": [100, 400], "20-40": [400, 1600], ">40": [1600, 1e10]}
def preds(k):
    d = {}
    for f in sorted(DATA.glob(f"test_{k}_*.pkl")): d.update(pickle.load(open(f, "rb")))
    return d
def scene(i): return "class" if i.startswith("Part") else "site"
def gts(D): return {i: truth(i, D[i][0][1], D[i][0][0]) for i in D}
def evaluate(D, G, I, bands=("all",), maxdet=300, dflt=False):
    anns, dets = [], []; imgs = []
    for n, i in enumerate(I, 1):
        s = 640 / max(D[i][0]); imgs.append(dict(id=n))
        for b in G[i]:
            x, y, X, Y = b[:4] * s; anns.append(dict(id=len(anns)+1, image_id=n, category_id=int(b[4]), bbox=[x, y, X-x, Y-y], area=(X-x)*(Y-y), iscrowd=0))
        p = D[i][1]; p = p[np.argsort(-p[:, 4])]
        if dflt: p = p[p[:, 4] >= .05][:100]
        q = p[:, :4].astype(float) * s
        for b, r in zip(q, p): dets.append([n, b[0], b[1], b[2]-b[0], b[3]-b[1], float(r[4]), int(r[5])])
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO(); c.dataset = dict(images=imgs, annotations=anns, categories=[dict(id=1), dict(id=2)]); c.createIndex()
        e = COCOeval(c, c.loadRes(np.array(dets)), "bbox")
        e.params.areaRng = [BANDS[b] for b in bands]; e.params.areaRngLbl = list(bands); e.params.maxDets = [maxdet]
        e.evaluate(); e.accumulate()
    return e
def ap(e, a=0):
    P = e.eval["precision"][:, :, :, a, 0]
    m = lambda x: round(float(x[x > -1].mean()) * 100, 2) if (x > -1).any() else None
    R = e.eval["recall"][0, :, a, 0]
    return dict(map=m(P), ap50=m(P[0]), ap75=m(P[5]), hat=m(P[:, :, 0]), person=m(P[:, :, 1]), hat50=m(P[0, :, 0]), person50=m(P[0, :, 1]), hat75=m(P[5,:,0]), person75=m(P[5,:,1]))
def match(p, g, iou=.5):
    """Class-agnostic greedy match by score. Returns (gt class, predicted class) pairs; 0 = nothing."""
    p = p[np.argsort(-p[:, 4])]; used = np.zeros(len(g), bool); out = []
    for d in p:
        j = -1
        if len(g):
            w = np.clip(np.minimum(d[2], g[:, 2]) - np.maximum(d[0], g[:, 0]), 0, None) * np.clip(np.minimum(d[3], g[:, 3]) - np.maximum(d[1], g[:, 1]), 0, None)
            u = w / ((d[2]-d[0])*(d[3]-d[1]) + (g[:, 2]-g[:, 0])*(g[:, 3]-g[:, 1]) - w); u[used] = 0; j = int(u.argmax())
            if u[j] < iou: j = -1
        if j >= 0: used[j] = True; out.append((int(g[j, 4]), int(d[5])))
        else: out.append((0, int(d[5])))
    return out + [(int(c), 0) for c in g[~used, 4]]
