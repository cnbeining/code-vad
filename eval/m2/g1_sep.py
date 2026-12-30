import m2lib as m, numpy as np
from g1_probe import lattice

def ema(x,g,a):
    """x averaged at rate a*g[t] (g is a 0..1 gate); starts from the first gated values"""
    o=np.zeros(len(x)); s=0.;w=1e-3;
    for t in range(len(x)):
        r=a*g[t]; s=s*(1-r)+r*x[t]; w=w*(1-r)+r; o[t]=s/w
    return o
def contour(F,v,maxstep=90.):
    """octave-folded cents contour with run ids; a run breaks on unvoiced >2 frames or a jump"""
    c=1200*np.log2(np.maximum(F,1)/100); T=len(c); out=np.zeros(T); age=np.zeros(T,int); last=None; gap=0; jump=np.zeros(T)
    for t in range(T):
        if not v[t]:
            gap+=1; out[t]=out[t-1] if t else 0; age[t]=0 if gap>2 or last is None else age[t-1]
            if gap>2: last=None
            continue
        x=c[t]
        if last is not None:
            x-=1200*np.round((x-last)/1200)
            jump[t]=abs(x-last)
            age[t]=age[t-1]+1 if jump[t]<maxstep*(1+gap) else 0
        else: age[t]=0
        last=x; gap=0; out[t]=x
    return out,age,jump
def feats(d):
    F,F2,R,Ri,ok=lattice(d); v=d["voicing"]>0.4
    c,age,jump=contour(F2,v); T=len(c); q=np.clip(d["llr"],0,2)/2*v
    o={"glide*":ema(d["glide"],np.clip(d["llr"],0,2)/2,.03),"held*":ema(d["held"],np.clip(d["llr"],0,2)/2,.03)}
    for L in (17,):
        full=age>=L; dl=np.zeros(T); dl[L:]=np.abs(c[L:]-c[:-L]); g=q*full
        o[f"D{L}"]=ema(np.minimum(dl,300),g,.03)
        o[f"slopelog{L}"]=ema(np.log(np.maximum(dl,5)),g,.03)
        o[f"plateau{L}"]=ema((dl<30)*1.,g,.03)
        o[f"plateau_all{L}"]=ema((full&(dl<30))*1.,np.clip(d["llr"],0,2)/2,.03)
        o[f"slope_all{L}"]=ema(np.where(full,np.minimum(dl,300),0.),np.clip(d["llr"],0,2)/2,.03)
    dl=np.zeros(T); dl[4:]=np.abs(c[4:]-c[:-4]); o["D4"]=ema(np.minimum(dl,150),q*(age>=4),.03)
    o["runlen"]=ema(np.minimum(age,50)*1.,q,.03)
    o["R"]=ema(np.minimum(R,80),q,.03); o["Ri"]=ema(np.minimum(Ri,40),q,.03); o["ok"]=ema(ok,q,.03)
    o["flux"]=ema(np.minimum(d["flux"],5),np.clip(d["llr"],0,2)/2,.1); o["persist"]=ema(d["persist"],np.clip(d["llr"],0,2)/2,.06)
    return o
if __name__=="__main__":
    m.build_raw(); dev=m.cu.Dev(); D={c:m.raw(w) for c,w in dev.waves.items()}
    S,sing,inst={}, {}, {}
    for r in dev.records:
        c=r["clip_id"]; k=m.kind(r)
        if k=="nonspeech": continue
        d=D[c]; y=dev.labels[c][0]; f=feats(d); on=d["llr"]>1
        tgt=[S] if k in("clean_speech","steady_noise","real_world") else [sing] if k=="singing" else [inst]
        for n,x in f.items():
            for z in tgt: z.setdefault(n,[]).append(x[on&(y if tgt[0] is S else True)])
    print(f"{'cue':14s} AUC speech>singing  speech>instr | mean speech / singing / instr   | per singing clip mean")
    for n in S:
        s,g,i=(np.concatenate(z[n]) for z in (S,sing,inst))
        print(f"{n:14s} {m.auc(g,s):.3f}  {m.auc(i,s):.3f} | {s.mean():8.3f} {g.mean():8.3f} {i.mean():8.3f} | "+" ".join(f"{x.mean():.2f}" for x in sing[n]))
