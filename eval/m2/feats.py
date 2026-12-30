"""Causal per-frame cues for the prototypes. gctx: context average that learns only above the noise (context.c)."""
import m2lib as m, numpy as np
from g1_probe import lattice
from g1_sep import contour
def presence(llr):
    e=np.log1p(np.maximum(llr,0)); n=1/(1+np.exp(1.5)); q=1/(1+np.exp(-3*(e-.5))); return np.maximum((q-n)/(1-n),0)
def gctx(cols,q,relax=.005):
    """cols: list of (x, rate, prior, gate or None)"""
    X=np.stack([c[0] for c in cols],1).astype(float); a=np.array([c[1] for c in cols]); pr=np.array([c[2] for c in cols],float)
    G=np.stack([q if c[3] is None else q*c[3] for c in cols],1)*a; R=relax*(1-q); s=pr.copy(); o=np.zeros_like(X)
    for t in range(len(X)): s=s+G[t]*(X[t]-s)+R[t]*(pr-s); o[t]=s
    return o.T
def pitch_cues(d):
    F,F2,R,Ri,ok=lattice(d); v=d["voicing"]>.4; c,age,jump=contour(F2,v); T=len(c); q=presence(d["llr"])
    def D(L): o=np.zeros(T); o[L:]=np.abs(c[L:]-c[:-L]); return o,(age>=L)*1.
    d4,g4=D(4); d8,g8=D(8); d17,g17=D(17)
    pl=(d17<30)*g17
    names=["D4","D8","D17","plateau","runlen","R","Ri","ok","mono"]
    o=gctx([(np.minimum(d4,150),.05,40,g4),(np.minimum(d8,200),.05,70,g8),(np.minimum(d17,300),.05,100,g17),(pl,.03,0,None),(np.minimum(age,50)*1.,.03,5,None),
            (np.minimum(R,80),.05,30,v*1.),(np.minimum(Ri,40),.05,18,v*1.),(ok,.05,.8,v*1.),((d4<12)*g4,.03,0,None)],q)
    return dict(zip(names,o))
def dct_basis(n,k): b=np.cos(np.pi*np.arange(k)[:,None]*(np.arange(n)+.5)/n); return b/np.sqrt((b*b).sum(1,keepdims=True))
def patch(E,W=25,Mf=6,Nt=5,pre=""):
    """ordered 2-D DCT over the last W frames of E (T,bands); (0,0) dropped, so a gain cancels exactly"""
    C=E@dct_basis(E.shape[1],Mf).T; T=len(E); P=np.vstack([np.repeat(C[:1],W-1,0),C]); B=dct_basis(W,Nt)
    win=np.lib.stride_tricks.sliding_window_view(P,W,axis=0)  # T,Mf,W oldest first
    o=np.einsum("tmw,nw->tmn",win,B); return {f"{pre}p{a}{b}":o[:,a,b] for a in range(Mf) for b in range(Nt) if a or b}
def patches(d):
    band,noise=d["band"],np.maximum(d["noise"],1e-12); q=presence(d["llr"])
    r=np.log(band+1e-3*band.mean(1,keepdims=True)+1e-13); s=np.log1p(np.minimum(band/noise,1e4))
    f=patch(r,pre="r"); f.update(patch(s,pre="s"))
    # articulation: context average of modulation magnitude, and spectral-shape velocity
    C=r@dct_basis(20,8).T; v=np.zeros(len(r)); v[3:]=np.sqrt(((C[3:,1:]-C[:-3,1:])**2).mean(1))
    fl=np.zeros_like(s); fl[2:]=s[2:]-s[:-2]; coh=np.abs(fl[:,1:].mean(1))/(np.abs(fl[:,1:]).mean(1)+.05)
    m4=np.sqrt(sum(f[f"sp{a}{b}"]**2 for a in range(0,4) for b in(2,3)))
    snr=s[:,3:16].mean(1); up=s[:,16:].mean(1)-snr
    o=gctx([(np.minimum(v,4),.05,1.,None),(coh,.05,.5,None),(m4,.03,2.,None),(up,.05,0.,None)],q)
    f.update(dict(zip(("cepvel","async","mod4","hf"),o))); f["snr"]=snr; f["snrhi"]=s[:,12:].mean(1); f["snrpk"]=np.sort(s,1)[:,-5:].mean(1); f["v_now"]=np.minimum(v,4); f["voic_now"]=d["voicing"]; f["conc_now"]=d["conc"]
    return f
RP=[f"rp{a}{b}" for a in range(6) for b in range(5) if a or b]; SP=["s"+x[1:] for x in RP]; WH=["cepvel","async","mod4","hf"]; INST=["snr","snrhi","snrpk","v_now","voic_now","conc_now"]
