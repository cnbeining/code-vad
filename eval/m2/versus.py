"""cv_dev.py's report of build/libcode_vad.so against a rival (default silero_v5): same folds, thresholds and paired intervals.
    .venv/bin/python eval/m2/versus.py [silero_v5|silero_v6|ten_10ms]"""
import tempfile
from concurrent.futures import ProcessPoolExecutor
from m2eval import *
def one(a): n,w=a; d=cv.Library(m.ROOT/"build/libcode_vad.so") if n=="new" else ev.dets.REGISTRY[n][1](); return ev.score_clip(d,w)[:2]
if __name__=="__main__":
    ev.require_fresh_build(); rival=sys.argv[1] if len(sys.argv)>1 else "silero_v5"; dev=cu.Dev(); B=Bench(dev); S=[]
    for role,n in (("baseline",rival),("candidate","new")):
        with ProcessPoolExecutor(3) as ex: got=list(ex.map(one,[(n,dev.waves[r["clip_id"]]) for r in dev.records]))
        dec=[g[1] if g[1] is not None else (g[0]>=.5).astype(np.uint8) for g in got]
        S.append(dict(cv.outer_folds([{"scores":[g[0] for g in got],"native":dec}],B.labels,dev.fold,"fa5")[1],role=role,name=n))
    cv.compare(dev.records,B.labels,dev.fold,dev.table,S)
