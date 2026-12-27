"""Builds every figure in the report from the saved measurements in data/."""
import csv
from scoring import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FIG = Path(__file__).resolve().parent / "figures"; J = lambda n: json.load(open(DATA / n))
B, O, INK, SUB = "#257de0", "#f47230", "#191919", "#666666"; N = {"rcnn": "Faster R-CNN", "yolo": "YOLOv8n"}; C = {"rcnn": B, "yolo": O}
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": SUB, "xtick.color": INK, "ytick.color": SUB, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": INK, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220})
S = {k: J(f"slices_{k}.json") for k in N}
def bars(ax, labels, vals, fmt="{:.0f}", top=None):
    x = np.arange(len(labels))
    for j, k in enumerate(N):
        b = ax.bar(x + (j - .5) * .36, vals[k], .33, color=C[k], label=N[k])
        for r, v in zip(b, vals[k]): ax.text(r.get_x() + r.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x, labels); ax.grid(axis="y", color="#e8e8e8", lw=.8); ax.tick_params(length=0); ax.set_ylim(0, top)
def save(f, n): f.savefig(FIG / n, bbox_inches="tight", facecolor="white"); plt.close(f)
# training
r = list(csv.DictReader(open(ROOT / "outputs/rcnn/training_history.csv"))); y = list(csv.DictReader(open(ROOT / "outputs/yolo/train_run/results.csv")))
f, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3)); e = [int(q["epoch"]) for q in r]
for c, l, s in (("train_loss", "Training loss", "--"), ("val_loss", "Validation loss", "-")):
    v = [float(q[c]) for q in r]; a.plot(e, v, s, marker="o", color=B, lw=2, ms=5, label=l)
a.set_title("Faster R-CNN: loss, 5 epochs"); a.set_xticks(e); a.set_xlabel("Epoch"); a.set_ylim(.3, .5); a.legend(); a.grid(axis="y", color="#e8e8e8")
e = [int(q["epoch"]) for q in y]
for c, l, s in (("metrics/mAP50(B)", "Validation AP50", "-"), ("metrics/mAP50-95(B)", "Validation mAP 50–95", "--")):
    b.plot(e, [100 * float(q[c]) for q in y], s, marker="o", color=O, lw=2, ms=4, label=l)
b.set_title("YOLOv8n: validation accuracy (%), 15 epochs"); b.set_xticks(e[::2]); b.set_xlabel("Epoch"); b.set_ylim(40, 100); b.legend(loc="center right", bbox_to_anchor=(1, .55)); b.grid(axis="y", color="#e8e8e8"); save(f, "training.png")
# domain
f, a = plt.subplots(figsize=(9.2, 3)); bars(a, ["Whole test set\n(both classes)", "Helmets\nworksite photos", "Bare heads\nworksite photos", "Bare heads\nclassroom CCTV"], {k: [S[k]["all"]["ap50"], S[k]["site"]["hat50"], S[k]["site"]["person50"], S[k]["class"]["person50"]] for k in N}, "{:.1f}", 124); a.set_yticks(range(0, 101, 20)); a.set_ylabel("AP50 (%)"); a.legend(ncol=2, loc="upper right"); save(f, "domain.png")
# operating curves
f, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
for a, c, t in ((ax[0], 2, "Bare heads"), (ax[1], 1, "Helmets")):
    for k in N:
        P = []
        for q in np.arange(.05, .96, .05):
            M = np.array(S[k]["sweep"][f"site@{round(q,2)}"]); 
            if M[:, c].sum() > 5: P.append((round(q, 2), 100 * M[c, c] / M[c].sum(), 100 * M[c, c] / M[:, c].sum()))
        P = np.array(P); a.plot(P[:, 1], P[:, 2], color=C[k], lw=2, label=N[k]); h = P[np.isclose(P[:, 0], .5)][0]; a.plot(h[1], h[2], "o", ms=9, color=C[k], mec="white", mew=1.5)
        a.annotate("0.5", (h[1], h[2]), xytext=(7, 5), textcoords="offset points", fontsize=10)
    a.set_title(t + ", worksite photos"); a.set_xlabel("Recall: share of real heads found (%)"); a.set_ylabel("Precision (%)"); a.set_xlim(0, 100); a.set_ylim(0, 102); a.grid(color="#e8e8e8"); a.legend(loc="lower left")
f.tight_layout(); save(f, "operating.png")
# size
f, a = plt.subplots(figsize=(9.2, 2.9)); Z = ["<10", "10-20", "20-40", ">40"]; bars(a, ["under 10 px", "10–20 px", "20–40 px", "over 40 px"], {k: [S[k]["site_size"][z]["ap50"] for z in Z] for k in N}, "{:.0f}", 112); a.set_ylabel("AP50 (%)"); a.set_xlabel("Head size after the photo is scaled to 640 px on its long side"); a.legend(ncol=2, loc="upper left"); save(f, "size.png")
# robustness
R = {k: J(f"robust_{k}.json") for k in N}; Q = ["clean", "lowres", "fog", "motion", "dark", "jpeg"]; L = ["Original", "Low\nresolution", "Haze", "Motion\nblur", "Low light", "Heavy\ncompression"]
f, a = plt.subplots(figsize=(9.2, 3)); bars(a, L, {k: [R[k][q]["ap"]["ap50"] for q in Q] for k in N}, "{:.0f}", 104); a.set_ylabel("AP50 (%)"); a.legend(ncol=2, loc="upper right"); save(f, "robust.png")
# speed
T = J("latency.json"); f, ax = plt.subplots(1, 3, figsize=(9.2, 2.9))
for a, t, g in ((ax[0], "Photos, GPU", lambda k: T[k]["gpu"]["repeat_mean"] and 1000 / T[k]["gpu"]["repeat_mean"]), (ax[1], "720p video end to end, GPU", lambda k: T[k]["video720_fps"]), (ax[2], "Photos, CPU only", lambda k: T[k]["cpu"]["fps"])):
    v = [g(k) for k in N]; q = a.bar(list(N.values()), v, .5, color=list(C.values())); a.set_title(t); a.tick_params(length=0); a.set_ylim(0, 100); a.grid(axis="y", color="#e8e8e8"); a.axhline(30, color=INK, lw=1, ls=":")
    for p, z in zip(q, v): a.text(p.get_x() + .25, z + (1.5 if not 24 < z < 31 else 8), f"{z:.1f}" if z < 20 else f"{z:.0f}", ha="center", fontweight="bold")
    a.text(.5, 32, "30 FPS camera", fontsize=9, color=SUB, ha="center")
ax[0].set_ylabel("Frames per second"); f.tight_layout(); save(f, "speed.png")
# pictures
D = {k: preds(k) for k in N}; GR, RD = (30, 170, 20), (40, 40, 220)
def draw(i, src, crop=None, width=900):
    im = load(i); h, w = im.shape[:2]; x0, y0, x1, y1 = crop or (0, 0, w, h); s = width / (x1 - x0)
    v = cv2.resize(im[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    P = truth(i, w, h) if src == "gt" else D[src][i][1][D[src][i][1][:, 4] >= .5][:, [0, 1, 2, 3, 5]]
    for b in P: cv2.rectangle(v, (int((b[0]-x0)*s), int((b[1]-y0)*s)), (int((b[2]-x0)*s), int((b[3]-y0)*s)), GR if b[4] == 1 else RD, 4)
    return v
def put(n, im): cv2.imwrite(str(FIG / n), im, [1, 90])
for i, n, c in (("000681", "ok", None), ("part2_000107", "cap", None), ("part2_000628", "flip", None), ("000811", "far", None), ("part2_001829", "glove", None)):
    h, w = load(i).shape[:2]; W0 = min(w, int(h * 1.75)); H0 = min(h, int(w / 1.75)); X = (w - W0) // 2; Y = (h - H0) // 2
    if n in ("flip","glove"): X = X
    for k in N: put(f"{n}_{k}.jpg", draw(i, k, (X, Y, X + W0, Y + H0)))
dup = J("overlap.json")["pairs"]; ex = [i for i in ids("test") if scene(i) == "class" and 25 <= len(truth(i, 9999, 9999)) <= 45][3]
for n, i in (("dom_site", "000681"), ("dom_class", ex)):
    h, w = load(i).shape[:2]; H0 = min(h, int(w / 1.75)); W0 = min(w, int(h * 1.75)); put(n + ".jpg", draw(i, "gt", ((w-W0)//2, (h-H0)//2, (w+W0)//2, (h+H0)//2)))
