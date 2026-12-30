"""Dev protocol and the whole probe suite for a candidate model, from cached C cues."""
from fit import *; import types, importlib.util, os
cv.JOBS=2
def _probes():
    p=m.ROOT/"build/fe/eval/probes.py"; sp=importlib.util.spec_from_file_location("fe_probes",p); mod=importlib.util.module_from_spec(sp); sp.loader.exec_module(mod); return mod
pr=_probes(); BASES=json.loads((m.ROOT/"eval/probe_baselines.json").read_text())
class Lab:
    def __init__(s):
        s.nc,s.nk=sizes(); s.D=load_ext(s.nc); s.dev=cu.Dev(); s.B=Bench(s.dev); s.F=dev_cues(s.dev,s.nc); s.data=pr.Data(m.Path(ev.DEFAULT_BENCH).resolve(),2); s.w={}
        p=m.ROOT/f"build/probecues_{cue_key()[:8]}.pkl"; s.wp=p; s.w=pickle.load(open(p,"rb")) if p.exists() else {}; s.new=0
    def cues(s,ws):
        ks=[hashlib.md5(np.ascontiguousarray(w).tobytes()).hexdigest() for w in ws]; todo={k:w for k,w in zip(ks,ws) if k not in s.w}
        if todo:
            with ThreadPoolExecutor(3) as ex: 
                for k,o in zip(todo,ex.map(lambda w:dump(w,s.nc)[:,:s.nc].astype(np.float32).copy(),todo.values())): s.w[k]=o
            s.new+=len(todo)
        return [s.w[k].astype(np.float64) for k in ks]
    def probes(s,prob,on,off,hang=3):
        """prob(list of cue arrays)->list of probabilities"""
        def score(ws):
            P=prob(s.cues(ws)); out=[]
            for p in P:
                d=np.zeros(len(p),np.uint8); a=0;h=0
                for t,v in enumerate(p):
                    if v>=on or (a and v>=off): a=1;h=hang
                    elif h>0: h-=1
                    else: a=0
                    d[t]=a
                out.append((p,d))
            return out
        r=pr.probe(None,s.data,score)
        if s.new: pickle.dump(s.w,open(s.wp,"wb"),protocol=4); s.new=0
        return r
    def bad(s,r):
        o={}
        for (n,b) in BASES.items():
            for k,(v,better,slack) in r.items():
                if better*(v-b[k])<-slack-1e-9: o.setdefault(k,(b[k],v))
        return o
    def trial(s,name,prob,ratio=.6,show=True,on=None):
        r=s.B.nested(lambda tr:None,lambda _,ids:prob([s.F[c] for c in ids]),name=name,quiet=not show); tau=float(np.mean(r["sys"]["tau5"])); on=on or tau; q=s.probes(prob,on,on*ratio); b=s.bad(q)
        y=np.concatenate([l[0] for l in s.B.labels])
        if show: print(f"    tau5 {tau:.4f} | {len(b)} probe regressions: "+"; ".join(f"{k} {v[0]:.3g}->{v[1]:.3g}" for k,v in b.items()),flush=True); print("    "+" ".join(f"{k.split(':')[0][3:]}:{k.split(':')[1][:6]}={q[k][0]:.3g}" for k in q if "whisper" in k and "recall" in k),"| P1 med/p90",q["P1 first decision median ms"][0],round(q["P1 first decision p90 ms"][0]),"| P2 zeros5/hiss20",q["P2 zeros 5 s: first decision ms"][0],q["P2 hiss -70 20 s: first decision ms"][0],"| mono0/1",round(q["P4 monotone0 clean: recall at tau5"][0],3),round(q["P4 monotone1 clean: recall at tau5"][0],3),"| clicks",q["P5 clicks that trigger, of 720"][0],flush=True)
        return r,q,b
