"""Usage: run_test_set.py rcnn|yolo [shard n_shards]  -> raw test-set detections, kept to very low confidence."""
import sys, time, pickle
from concurrent.futures import ThreadPoolExecutor
from common import *
k = sys.argv[1]
m = RCNN(score=0.001, max_det=300) if k == "rcnn" else YOLOv8()
sh, n = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 2 else (0, 1)
I = ids("test")[sh::n]; out = {}; t0 = time.time()
with ThreadPoolExecutor(4) as ex:
    for s in range(0, len(I), 32):
        c = I[s:s+32]
        for i, im in zip(c, ex.map(load, c)):
            out[i] = (im.shape[:2], m(im).astype("float32"))
        if s % 320 == 0: print(k, s, round(time.time()-t0), flush=True)
pickle.dump(out, open(DATA / f"test_{k}_{sh}.pkl", "wb")); print("done", len(out), round(time.time()-t0))
