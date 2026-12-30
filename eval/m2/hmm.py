from g3_fit import *; import pickle
def pad(L): n=max(map(len,L)); o=np.zeros((n,len(L))); [o.__setitem__((slice(0,len(x)),i),x) for i,x in enumerate(L)]; return o
def forward(ss,kappa=.2,a01=.01,a10=.02,cap=8.):
    """causal forward filter: L = kappa*s + log((a11 e^L + a01)/(a10 e^L + a00)); s limited to +-cap/kappa... prob in log-odds"""
    S=pad(ss); L=np.full(S.shape[1],np.log(a01/a10)); o=np.zeros_like(S)
    for t in range(len(S)):
        e=np.exp(np.clip(L,-30,30)); L=np.clip(kappa*S[t],-cap,cap)+np.log(((1-a10)*e+a01)/(a10*e+1-a01)); o[t]=L
    return [o[:len(x),i] for i,x in enumerate(ss)]
class S2(Suite):
    def run2(s,cols,post,name,kw,fitcls=None,pen=None):
        B=s.B; ids=[r["clip_id"] for r in B.rec]
        def fit(train):
            W=B.weights(train); x=np.concatenate([s.X(ids[i],cols) for i in train]); w=np.concatenate([np.full(len(B.labels[i][0]),W[i]) for i in train])
            return Gauss(x,np.concatenate([classes(B,i,s.F[ids[i]]) for i in train]),w,**kw)
        key=(tuple(cols),tuple(sorted(kw.items()))); s.memo=getattr(s,"memo",{}); s.sm=getattr(s,"sm",{})
        def fitm(train):
            k=(key,tuple(train)); 
            if k not in s.memo: s.memo[k]=fit(train)
            return s.memo[k]
        def raw(mod,c):
            k=(id(mod),c)
            if k not in s.sm: s.sm[k]=mod(s.X(c,cols))
            return s.sm[k]
        return B.nested(fitm,lambda mod,cl:post([raw(mod,c) for c in cl],cl),name=name)
def suite():
    dev=cu.Dev(); B=Bench(dev); return S2(B,pickle.load(open(m.ROOT/"build/feat.pkl","rb")))
if __name__=="__main__":
    S=suite(); base=G1+feats.RP+feats.WH; I=feats.INST
    for nm,cols in (("G1+rp+wh",base),("G1+rp+wh+inst",base+I)):
        for kn,kw in (("lda",{}),("qda.3",dict(alpha=.3,shrink=.1))):
            S.run2(cols,lambda ss,cl:cu.temporal(ss,[S.F[c]["llr"] for c in cl]),f"{kn} {nm} envelope",kw)
            for kap,a01,a10 in ((.1,.01,.02),(.2,.01,.02),(.4,.01,.02),(.2,.002,.005),(.2,.03,.05)):
                S.run2(cols,lambda ss,cl:forward(ss,kap,a01,a10),f"{kn} {nm} hmm k{kap} {a01}/{a10}",kw)
