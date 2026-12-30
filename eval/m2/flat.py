"""Flat-pitch copies of external clean speech, by the vocoder of eval/probes.py, with 0.5 to 2 % of
pitch jitter: no voice has none.
Speakers are vad-train-ext's: no probe or dev audio is in here."""
from fit import *
from multiprocessing import Pool
def one(a):
    r,k,out=a; import probes as P
    x=wav(r); A,f0,res=P.analyse(x)
    if not (f0>0).any(): return None
    med=np.median(f0[f0>0]); rng=np.random.default_rng(50000+k); jit=(.005,.01,.02)[k%3]; flat=np.where(f0>0,med*rng.uniform(.85,1.2)*(1+jit*rng.standard_normal(len(f0))),0.)
    w=P.synth(A,flat,res,"pulse",seed=k); np.save(out/f"{k:03d}.npy",w); return dict(k=k,segs=r["speech_segments_ms"],group=r["group_id"],src=r["clip_id"])
def make(out):
    out.mkdir(parents=True,exist_ok=True); pick=[];seen=set()
    for r in manifest():
        if r["class_label"]=="speech_clean" and r["group_id"] not in seen and r["subcategory"].startswith("anechoic"): seen.add(r["group_id"]); pick.append(r)
    with Pool(3) as p: got=[g for g in p.imap(one,[(r,k,out) for k,r in enumerate(pick[:60])]) if g]
    (out/"index.json").write_text(json.dumps(got)); return len(got)
if __name__=="__main__": print(make(FLAT),"clips")
