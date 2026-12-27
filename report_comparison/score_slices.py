import sys
from scoring import *
k = sys.argv[1]; D = preds(k); G = gts(D); I = ids("test"); R = {}
dup = {a: d for a, b, d in json.load(open(DATA / "overlap.json"))["pairs"]}
S = {"all": I, "site": [i for i in I if scene(i) == "site"], "class": [i for i in I if scene(i) == "class"]}
S["clean"] = [i for i in I if dup[i] > 12]; S["site_clean"] = [i for i in S["site"] if dup[i] > 12]; S["class_clean"] = [i for i in S["class"] if dup[i] > 12]
for n, lo, hi in (("1-5", 1, 5), ("6-20", 6, 20), ("21-50", 21, 50), ("51+", 51, 9999)): S["crowd " + n] = [i for i in I if lo <= len(G[i]) <= hi]
R["counts"] = {s: [len(L), *[int(sum((G[i][:, 4] == c).sum() for i in L)) for c in (1, 2)]] for s, L in S.items()}
R["old_config"] = ap(evaluate(D, G, I, maxdet=100, dflt=True))
for s, L in S.items():
    if s in ("all", "site"):
        e = evaluate(D, G, L, bands=tuple(BANDS)); R[s] = ap(e); R[s + "_size"] = {b: ap(e, n) for n, b in enumerate(BANDS)}
        if s == "site": R["site_pr"] = e.eval["precision"][0, :, :, 0, 0].tolist()
    else: R[s] = ap(evaluate(D, G, L))
R["sweep"] = {}
for s in ("all", "site", "class", "site_clean"):
    for t in [round(x, 2) for x in np.arange(.05, .96, .05)]:
        M = np.zeros((3, 3), int)
        for i in S[s]:
            p = D[i][1]
            for a, b in match(p[p[:, 4] >= t], G[i]): M[a, b] += 1
        R["sweep"][f"{s}@{t}"] = M.tolist()
json.dump(R, open(DATA / f"slices_{k}.json", "w"))
print(k, {a: b for a, b in R.items() if a not in ("sweep", "site_pr")}); print({a: b for a, b in R["sweep"].items() if a.endswith(("@0.5","@0.3"))})
