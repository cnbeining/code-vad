from two import *
def stat_cues(d):
    """context mean/spread of cepstra, level, voicing and flux; learns only above the noise"""
    band=d["band"]; q=presence_(d["llr"]); T=len(q); r=np.log(band+1e-3*band.mean(1,keepdims=True)+1e-13); C=r@feats.dct_basis(20,8).T
    P=np.abs(d["X"])**2; lv=10*np.log10(P[:,g2.SEL].sum(1)+1e-9); f_=np.arange(257)*31.25
    cen=(P[:,3:243]*np.log(f_[3:243])).sum(1)/(P[:,3:243].sum(1)+1e-12)
    x=np.c_[C[:,1:],cen,d["voicing"],np.minimum(d["flux"],6)]; n=x.shape[1]; f={}
    for nm,a in (("f",.05),("s",.012)):
        mu=np.array([-2,0,0,0,0,0,0,6.8,.3,2.5]); v=np.ones(n)*.5; oM=np.zeros((T,n)); oV=np.zeros((T,n))
        for t in range(T):
            e=x[t]-mu; mu=mu+a*q[t]*e; v=v+a*q[t]*(e*e-v); oM[t]=mu; oV[t]=v
        for j in range(n):
            if nm=="s" or j<7: f[f"m{nm}{j}"]=oM[:,j]
            f[f"v{nm}{j}"]=.5*np.log(oV[:,j]+1e-4)
    # level dynamics: slow peak, spread below it, share of low frames, crossings rate
    pk=lv[0]; m1=lv[0]; low=.3; sd=30.; cr=.05; prev=0; o=np.zeros((T,4)); dut=.3
    for t in range(T):
        pk=max(lv[t],pk-.05); g=1. if pk-lv[t]<35 else .2; dd=min(pk-lv[t],35)
        m1+=.01*g*(dd-m1) if t else 0; 
        if t==0: m1=10.
        sd+=.01*g*((dd-m1)**2-sd); lo=dd>m1; low+=.01*(lo-low); cr+=.01*((lo!=prev)-cr); prev=lo; dut+=.01*(q[t]-dut); o[t]=(m1,.5*np.log(sd+1),cr,dut)
    f.update(dict(zip(("dyn_mean","dyn_sd","dyn_cross","duty"),o.T))); return f
presence_=feats.presence
ST=[f"mf{j}" for j in range(7)]+[f"vf{j}" for j in range(10)]+[f"ms{j}" for j in range(10)]+[f"vs{j}" for j in range(10)]+["dyn_mean","dyn_sd","dyn_cross","duty"]
class SubQDA:
    """LDA projection to nd dims, then one full Gaussian per class there: closed form"""
    def __init__(s,x,c,w,nd=8,shrink=.05,alpha=.5):
        s.mu=w@x/w.sum(); s.sd=np.sqrt(w@(x-s.mu)**2/w.sum())+1e-9; z=np.clip((x-s.mu)/s.sd,-CLIP,CLIP); n=x.shape[1]
        s.ids=[k for k in np.unique(c) if w[c==k].sum()>1e-3]; W=np.zeros((n,n)); ms=[];pr=[]
        for k in s.ids: q=c==k; ww=w[q]/w[q].sum(); m_=ww@z[q]; d=z[q]-m_; W+=w[q].sum()*((d*ww[:,None]).T@d); ms.append(m_); pr.append(w[q].sum())
        W/=sum(pr); W=(1-shrink)*W+shrink*np.eye(n)*np.trace(W)/n; M=np.array(ms); pr=np.array(pr)/sum(pr); sp=np.array([k%100<3 for k in s.ids])
        b=np.where(sp,.5*pr/pr[sp].sum(),.5*pr/pr[~sp].sum()); m0=b@M; Bt=((M-m0)*b[:,None]).T@(M-m0); L=np.linalg.inv(np.linalg.cholesky(W)); e,U=np.linalg.eigh(L@Bt@L.T)
        s.A=(L.T@U[:,::-1][:,:nd]); y=z@s.A; s.g=[]; s.sp=sp
        for k,p in zip(s.ids,pr):
            q=c==k; ww=w[q]/w[q].sum(); m_=ww@y[q]; d=y[q]-m_; S=(1-alpha)*np.eye(y.shape[1])+alpha*((d*ww[:,None]).T@d); s.g.append((np.log(p)-.5*np.linalg.slogdet(S)[1],m_,np.linalg.inv(S)))
    def __call__(s,x):
        y=np.clip((x-s.mu)/s.sd,-CLIP,CLIP)@s.A; g=np.array([p-.5*np.einsum("ij,jk,ik->i",y-m_,P,y-m_) for p,m_,P in s.g]); l=lambda a:np.logaddexp.reduce(a,0); return l(g[s.sp])-l(g[~s.sp])
class S4(S3):
    def run4(s,kc,ac,comb,name,make,cls=classes,key=""):
        B=s.B; ids=[r["clip_id"] for r in B.rec]; s.memo=getattr(s,"memo",{}); s.sm=getattr(s,"sm",{}); key=(tuple(kc),tuple(ac),key or name)
        def fit(train):
            k=(key,tuple(train))
            if k not in s.memo:
                W=B.weights(train); x=np.concatenate([s.X(ids[i],kc) for i in train]); w=np.concatenate([np.full(len(B.labels[i][0]),W[i]) for i in train])
                s.memo[k]=(make(x,np.concatenate([cls(B,i,s.F[ids[i]]) for i in train]),w),s.fit_act(train,ac))
            return s.memo[k]
        def raw(mod,c):
            k=(id(mod),c)
            if k not in s.sm: s.sm[k]=(mod[0](s.X(c,kc)),mod[1](s.X(c,ac)))
            return s.sm[k]
        return B.nested(fit,lambda mod,cl:comb([raw(mod,c)[0] for c in cl],[raw(mod,c)[1] for c in cl],cl),name=name)
def suite4():
    dev=cu.Dev(); B=Bench(dev); p=m.ROOT/"build/feat4.pkl"
    if not p.exists():
        F=pickle.load(open(m.ROOT/"build/feat3.pkl","rb"))
        for c,w in dev.waves.items(): F[c].update(stat_cues(m.raw(w)))
        pickle.dump(F,open(p,"wb"))
    return S4(B,pickle.load(open(p,"rb")))
def classes2(B,i,F):  # speech split by recording kind too
    c=classes(B,i,F); k={"clean_speech":0,"steady_noise":100,"real_world":200}.get(B.kind[i],0); return np.where(c<3,c+k,c)
if __name__=="__main__":
    S=suite4(); P1=product(1.,.03,.05); P2=product(.4)
    KB=BASE+I
    for nm,cols in (("base+inst",KB),("+stats",KB+ST),("no patch +stats",G1+feats.WH+I+ST)):
        S.run4(cols,ACT,P1,f"lda {nm}",lambda x,c,w:Gauss(x,c,w))
        for nd in (5,8): S.run4(cols,ACT,P1,f"subqda{nd} {nm}",lambda x,c,w:SubQDA(x,c,w,nd))
        S.run4(cols,ACT,P1,f"subqda11 13cls {nm}",lambda x,c,w:SubQDA(x,c,w,11),classes2)
        S.run4(cols,ACT,P1,f"subqda11 13cls sh.2 {nm}",lambda x,c,w:SubQDA(x,c,w,11,.2),classes2)
