import m2lib as m, numpy as np, feats
from g2_level import *
from g1_probe import lattice
m.build_raw(); dev=m.cu.Dev(); names=m.cu.cue_names(); res={}
def ema(x,a):
    o=np.zeros(len(x)); s=x[0]
    for t,v in enumerate(x): s+=a*(v-s); o[t]=s
    return o
def gauss2(L,lag=1,tau0=600,tau1=300,s=3.5,sep=5.,out="diff"):
    """EM-like tracker with fixed equal sigma and sufficient statistics; 6 s / 3 s memories"""
    n0=n1=1e-3; S0=L[0]*n0; S1=(L[0]+10)*n1; mu0=L[0]; mu1=mu0+10; pi=.5; o=np.zeros((len(L),3))
    for t,x in enumerate(L):
        z=((x-mu1)**2-(x-mu0)**2)/(2*s*s); r=1/(1+np.exp(np.clip(z,-30,30)))  # P(fg)
        if x>mu1: r=1.
        if x<mu0: r=0.
        n0=n0*(1-1/tau0)+(1-r); S0=S0*(1-1/tau0)+(1-r)*x; n1=n1*(1-1/tau1)+r; S1=S1*(1-1/tau1)+r*x
        mu0=S0/n0; mu1=max((S1+2*(mu0+10))/(n1+2),mu0+sep); o[t]=(x-mu0,mu1-mu0,x-.5*(mu0+mu1))
    return o
for r in dev.babble:
    c=r["clip_id"]; d=m.raw(dev.waves[c]); y=dev.labels[c][0]; Lr=level(d)[1]; f={}
    for sm in(.3,.1,.06,.03):
        L=ema(Lr,sm); f[f"oracle median, ema {sm}"]=L-np.median(L); f[f"two-slow ema {sm}"]=two(L,up=.0015)[:,0]
        g=gauss2(L); f[f"gauss2 L-mu0 ema {sm}"]=g[:,0]; f[f"gauss2 mid ema {sm}"]=g[:,2]
    g=np.array([sum(Lr[max(0,t-9):t+11])/len(Lr[max(0,t-9):t+11]) for t in range(len(Lr))]); f["ORACLE noncausal 200ms, median"]=g-np.median(g)
    F0,F2,R,Ri,ok=lattice(d); v=d["voicing"]; f["voicing"]=ema(v,.1); f["-R"]=-ema(np.minimum(R,80),.1); f["ok"]=ema(ok,.1); f["conc"]=ema(d["conc"],.1)
    f["flux"]=ema(d["flux"],.1); f["glide"]=ema(d["glide"],.05); f.update({"ctx "+k:x for k,x in feats.pitch_cues(d).items()})
    q=m.cu.dump(dev.waves[c],len(names))[0]; f.update({"cue "+n:q[:,j] for j,n in enumerate(names)})
    L=ema(Lr,.1); G=gauss2(L)[:,0]; f["gauss2/4 + 6*voicing"]=G/4+6*f["voicing"]; f["gauss2/4 +3 voic"]=G/4+3*f["voicing"]
    for n,x in f.items(): res.setdefault(n,[]).append((r["snr_db"],x,y))
for n,v in res.items():
    a=[m.auc(np.concatenate([x[~y] for s,x,y in v if S in(None,s)]),np.concatenate([x[y] for s,x,y in v if S in(None,s)])) for S in(None,10,5,0)]
    print(f"{n:32s} all {a[0]:.3f}  10dB {a[1]:.3f} 5dB {a[2]:.3f} 0dB {a[3]:.3f}")
