"""Flat-pitch copies of external clean speech, by the vocoder of eval/probes.py, with 0.5 to 2 % of
pitch jitter: no voice has none.
Speakers are vad-train-ext's: no probe or dev audio is in here."""
from fit import *; import importlib.util, wave
from multiprocessing import Pool
OUT=m.ROOT/"build/flat"
def one(a):
    r,k=a; import probes as P
    x=ev.load_wav((EXT/r["wav_path"]).read_bytes(),dict(r)); A,f0,res=P.analyse(x)
    if not (f0>0).any(): return None
    med=np.median(f0[f0>0]); rng=np.random.default_rng(50000+k); jit=(.005,.01,.02)[k%3]; flat=np.where(f0>0,med*rng.uniform(.85,1.2)*(1+jit*rng.standard_normal(len(f0))),0.)
    w=P.synth(A,flat,res,"pulse",seed=k); np.save(OUT/f"{k:03d}.npy",w); return dict(k=k,segs=r["speech_segments_ms"],group=r["group_id"],src=r["clip_id"])
if __name__=="__main__":
    OUT.mkdir(exist_ok=True); recs=[json.loads(l) for l in (EXT/"manifest_train.jsonl").read_text().splitlines()]; pick=[];seen=set()
    for r in recs:
        if r["class_label"]=="speech_clean" and r["group_id"] not in seen and r["subcategory"].startswith("anechoic"): seen.add(r["group_id"]); pick.append(r)
    pick=pick[:60]
    with Pool(3) as p: got=[g for g in p.imap(one,[(r,k) for k,r in enumerate(pick)]) if g]
    (OUT/"index.json").write_text(json.dumps(got)); print(len(got),"clips")
