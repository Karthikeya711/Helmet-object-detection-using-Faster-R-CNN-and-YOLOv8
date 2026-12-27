"""Exact and near-duplicate images between the test split and train/val (128-bit difference hash)."""
import hashlib, json, time
from concurrent.futures import ThreadPoolExecutor
from common import *
def h(i):
    raw = image_path(i).read_bytes()
    g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8 | cv2.IMREAD_IGNORE_ORIENTATION)
    a = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(int); b = cv2.resize(g, (8, 9), interpolation=cv2.INTER_AREA).astype(int)
    return hashlib.md5(raw).hexdigest(), np.r_[(a[:,1:]>a[:,:-1]).ravel(), (b[1:]>b[:-1]).ravel()]
t=time.time(); H={}
with ThreadPoolExecutor(4) as ex:
    for s in ("train","val","test"):
        L=ids(s); r=list(ex.map(h,L)); H[s]=(L,[x[0] for x in r],np.array([x[1] for x in r]))
TL=H["train"][0]+H["val"][0]; TM=set(H["train"][1]+H["val"][1]); TV=np.r_[H["train"][2],H["val"][2]].astype(np.int16)
L,M,V=H["test"]; V=V.astype(np.int16)
d=(V@(1-TV).T)+((1-V)@TV.T); j=d.argmin(1); mn=d.min(1)
res=dict(exact=sum(m in TM for m in M), le4=int((mn<=4).sum()), le8=int((mn<=8).sum()), le12=int((mn<=12).sum()),
  pairs=[(L[k],TL[j[k]],int(mn[k])) for k in np.argsort(mn)], sec=round(time.time()-t))
json.dump(res,open(DATA/"overlap.json","w")); print({k:v for k,v in res.items() if k!="pairs"}, res["pairs"][:8])
