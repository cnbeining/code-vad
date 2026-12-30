import m2lib as m, numpy as np
F=np.arange(257)*31.25; SEL=(F>=300)&(F<3400)
def level(d,sm=.3):
    P=np.abs(d["X"])**2; L=10*np.log10(P[:,SEL].sum(1)+1e-9); o=np.zeros(len(L)); s=L[0]
    for t,x in enumerate(L): s+=sm*(x-s) if x<s else min(1,2*sm)*(x-s); o[t]=s
    return o,L
def two(L,up=.004,dn=.02,sep=4.,s0=3.):
    """causal hard/soft 2-cluster: background mu0/sigma0, foreground mu1. cov floor 1.5 dB"""
    n=len(L); mu0=mu1=None; v0=s0**2; v1=s0**2; o=np.zeros((n,4)); 
    for t,x in enumerate(L):
        if t<3 or mu0 is None:
            mu0=x; mu1=x+8; o[t]=(0,0,s0,8); continue
        a=np.exp(-.5*(x-mu0)**2/v0)/np.sqrt(v0); b=np.exp(-.5*(x-mu1)**2/v1)/np.sqrt(v1)
        r=1. if x<mu0 else 0. if x>mu1 else b/(a+b+1e-30); r=1-r if (mu0<=x<=mu1) else r
        k=min(1.,1/(t-1)) if t<50 else 0
        a0=max(dn if x<mu0 else up*3,k)*r; a1=max(.02,k)*(1-r)
        v0+=a0*((x-mu0)**2-v0); mu0+=a0*(x-mu0); mu1+=a1*(x-mu1); v1+=a1*((x-mu1)**2-v1)
        v0=min(max(v0,2.25),36); v1=min(max(v1,2.25),36)
        if mu1<mu0+sep: mu1=mu0+sep
        o[t]=(x-mu0,(x-mu0)/np.sqrt(v0),np.sqrt(v0),mu1-mu0)
    return o
def quant(L,q=.3,rate=.15):
    """stochastic-approximation quantile in dB"""
    z=L[0];o=np.zeros(len(L))
    for t,x in enumerate(L):
        g=rate*(8 if t<100 else 1); z+=g*(q if x>z else q-1); o[t]=x-z
    return o
if __name__=="__main__":
    m.build_raw(); dev=m.cu.Dev(); res={}
    for r in dev.babble:
        c=r["clip_id"]; d=m.raw(dev.waves[c]); y=dev.labels[c][0]; L,Lr=level(d)
        T=two(L); f={"two L-mu0":T[:,0],"two d":T[:,1],"level (oracle norm: -clip median)":L-np.median(L),"llr":d["llr"]}
        for q in(.2,.35,.5): f[f"quantile {q}"]=quant(L,q)
        T8=two(L,up=.0015); f["two slow L-mu0"]=T8[:,0]; f["two slow d"]=T8[:,1]
        for sm in(.1,.05): f[f"quant .35 smooth {sm}"]=quant(level(d,sm)[0],.35)
        for n,x in f.items(): res.setdefault(n,[]).append((r["snr_db"],x,y))
    for n,v in res.items():
        a=[m.auc(np.concatenate([x[~y] for s,x,y in v if S in(None,s)]),np.concatenate([x[y] for s,x,y in v if S in(None,s)])) for S in(None,10,5,0)]
        print(f"{n:36s} all {a[0]:.3f}  10dB {a[1]:.3f} 5dB {a[2]:.3f} 0dB {a[3]:.3f}")
