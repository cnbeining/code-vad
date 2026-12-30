from lab import *
def tempo(M,worth=.1,start=.003,stop=.006,aks=1.,aoff=0.,conf=0.,relax=.005,att=.7,rel=.8,init=None,cap=8.,gp=1.):
    """conf>0: evidence also counts by how much sound has been heard, learned at rate conf"""
    def f(xs):
        ks=[M.kind(x) for x in xs]; as_=[M.active(x)*aks+aoff for x in xs]; n=max(map(len,ks)); K=np.zeros((n,len(ks))); A=np.full((n,len(ks)),-30.); Q=np.zeros((n,len(ks)))
        for i,x in enumerate(xs):
            e=x[:,0]; no=1/(1+np.exp(1.5)); K[:len(x),i]=ks[i]; A[:len(x),i]=as_[i]; Q[:len(x),i]=np.where(e>0,np.maximum((1/(1+np.exp(-3*(e-.5)))-no)/(1-no),0),0)
        L=np.full(len(ks),np.log(start/stop) if init is None else init); p=np.zeros(len(ks)); c=np.zeros(len(ks)); o=np.zeros_like(K)
        for t in range(n):
            now=logistic(A[t]); e=np.exp(L); c=c+conf*Q[t]*(1-c)-relax*(1-Q[t])*c; w=worth*(c if conf else 1.)
            L=now*np.clip(w*K[t],-cap,cap)+np.log(((1-stop)*e+start)/(stop*e+1-start)); v=logistic(L)*now**gp; p=p+np.where(v>p,att,rel)*(v-p); o[t]=p
        return [o[:len(k),i] for i,k in enumerate(ks)]
    return f
S5=dict(SHARE,flat=0,whisper=.05,noise_steady=.14,noise_step=.07)
if __name__=="__main__":
    L=Lab(); M=Model(L.nk,*ext_sets(L.D,L.nk,S5),nd=8,shrink=.05,alpha=.3)
    L.trial("as shipped",tempo(M))
    for cf in (.02,.05,.1): L.trial(f"conf {cf}",tempo(M,conf=cf))
    L.trial("conf .05 act*1.3",tempo(M,conf=.05,aks=1.3)); L.trial("conf .05 act*1.6",tempo(M,conf=.05,aks=1.6)); L.trial("conf .05 act-1",tempo(M,conf=.05,aoff=-1))
    L.trial("conf .05 worth .05",tempo(M,conf=.05,worth=.05)); L.trial("conf .05 .01/.01",tempo(M,conf=.05,start=.01,stop=.01))
