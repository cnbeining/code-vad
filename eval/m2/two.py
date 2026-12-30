from hmm import *; import g2_level as g2, time
def ema(x,a,b=None):
    b=a if b is None else b; o=np.zeros(len(x)); s=x[0]
    for t,v in enumerate(x): s+=(a if v>s else b)*(v-s); o[t]=s
    return o
def activity(d,L=None):
    """fast 'sounding now' cues: SNR in 4 band groups now and lately, and the drop from the recent level"""
    s=np.log1p(np.minimum(d["band"]/np.maximum(d["noise"],1e-12),1e4)); e=np.log1p(np.maximum(d["llr"],0)); T=len(e); f={}
    P=np.abs(d["X"])**2; lv=10*np.log10(P[:,g2.SEL].sum(1)+1e-9)
    for j,(a,b) in enumerate(((1,5),(5,10),(10,15),(15,20))): f[f"a_s{j}"]=s[:,a:b].mean(1)
    f["a_e"]=e; roll=lambda x,W,fn: fn(np.lib.stride_tricks.sliding_window_view(np.r_[np.repeat(x[:1],W-1),x],W),1)
    f["a_emax6"]=roll(e,6,np.max); f["a_emean4"]=roll(e,4,np.mean); f["a_emean12"]=roll(e,12,np.mean)
    pk=np.zeros(T); p=lv[0]
    for t,x in enumerate(lv): p=max(x,p-.15); pk[t]=p     # 15 dB/s decay
    f["a_drop"]=np.maximum(lv-pk,-40); f["a_dropmax4"]=roll(f["a_drop"],4,np.max); f["a_voic"]=d["voicing"]; f["a_voic5"]=roll(d["voicing"],5,np.mean)
    f["a_rise"]=lv-roll(lv,20,np.min); f["lv"]=lv
    return f
ACT=["a_s0","a_s1","a_s2","a_s3","a_e","a_emax6","a_emean4","a_emean12","a_drop","a_dropmax4","a_voic","a_voic5","a_rise"]
class S3(S2):
    def fit_act(s,train,cols,lam=.001):
        B=s.B; ids=[r["clip_id"] for r in B.rec]; tr=[i for i in train if B.labels[i][0].any()]; W=B.weights(train)
        x=np.concatenate([s.X(ids[i],cols) for i in tr]); y=np.concatenate([B.labels[i][0] for i in tr]); w=np.concatenate([np.full(len(B.labels[i][0]),W[i]) for i in tr]); w=w/w.sum()
        g=Gauss(x,np.where(y,0,3),w,shrink=.02); return g
    def run3(s,kc,ac,comb,name,kw,acts=True):
        B=s.B; ids=[r["clip_id"] for r in B.rec]; s.memo=getattr(s,"memo",{}); s.sm=getattr(s,"sm",{}); key=(tuple(kc),tuple(ac),tuple(sorted(kw.items())))
        def fit(train):
            k=(key,tuple(train))
            if k not in s.memo:
                W=B.weights(train); x=np.concatenate([s.X(ids[i],kc) for i in train]); w=np.concatenate([np.full(len(B.labels[i][0]),W[i]) for i in train])
                s.memo[k]=(Gauss(x,np.concatenate([classes(B,i,s.F[ids[i]]) for i in train]),w,**kw),s.fit_act(train,ac))
            return s.memo[k]
        def raw(mod,c):
            k=(id(mod),c)
            if k not in s.sm: s.sm[k]=(mod[0](s.X(c,kc)),mod[1](s.X(c,ac)))
            return s.sm[k]
        return B.nested(fit,lambda mod,cl:comb([raw(mod,c)[0] for c in cl],[raw(mod,c)[1] for c in cl],cl),name=name)
def smooth(ps,a=.7,r=.8): return [ema(np.r_[0,p],a,r)[1:] for p in ps]
def product(kap=.4,a01=.01,a10=.02,ks=1.,off=0.,sm=(.7,.8)):
    def f(ss,aa,cl):
        L=forward(ss,kap,a01,a10); return smooth([logistic(l)*logistic(ks*a+off) for l,a in zip(L,aa)],*sm)
    return f
def suite3():
    dev=cu.Dev(); B=Bench(dev); p=m.ROOT/"build/feat3.pkl"
    if not p.exists():
        F=pickle.load(open(m.ROOT/"build/feat.pkl","rb"))
        for c,w in dev.waves.items(): F[c].update(activity(m.raw(w)))
        pickle.dump(F,open(p,"wb"))
    return S3(B,pickle.load(open(p,"rb")))
BASE=G1+feats.RP+feats.WH; I=feats.INST
if __name__=="__main__":
    S=suite3()
    for nm,cols in (("base",BASE),("base+inst",BASE+I)):
        for kn,kw in (("lda",{}),("qda.3",dict(alpha=.3,shrink=.1))):
            for pn,p in (("k.4",product()),("k.2",product(.2)),("k1 .03/.05",product(1.,.03,.05)),("k.4 act+1",product(off=1.)),("k.4 act+2",product(off=2.)),("k.4 act*.5",product(ks=.5)),("memoryless*act",lambda ss,aa,cl:smooth([logistic(x*.5)*logistic(a) for x,a in zip(ss,aa)]))):
                S.run3(cols,ACT,p,f"{kn} {nm} {pn}",kw)
