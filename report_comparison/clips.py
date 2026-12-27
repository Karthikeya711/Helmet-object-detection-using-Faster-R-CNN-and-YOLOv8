"""Simulated camera clips: a moving 1280x720 window over a real test photo plus sensor noise and video compression."""
from common import *
def clip(i, frames=40, size=(1280, 720), seed=0):
    im = load(i); h, w = im.shape[:2]; g = truth(i, w, h); W, H = size; r = np.random.default_rng(seed)
    bw = min(w, h * W / H); F = []
    for k in range(frames):
        a = k / (frames - 1); cw = bw * (.92 - .17 * a); ch = cw * H / W
        x = (w - cw) * (.5 + .4 * np.sin(2.2 * a)) ; y = (h - ch) * (.5 - .4 * np.sin(1.7 * a)); s = W / cw
        M = np.array([[s, 0, -x * s], [0, s, -y * s]])
        f = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        f = np.clip(f + r.normal(0, 4, f.shape), 0, 255).astype(np.uint8)
        f = cv2.imdecode(cv2.imencode(".jpg", f, [1, 60])[1], 1)
        b = g.copy(); b[:, [0, 2]] = (b[:, [0, 2]] - x) * s; b[:, [1, 3]] = (b[:, [1, 3]] - y) * s
        F.append((f, b))
    return F
