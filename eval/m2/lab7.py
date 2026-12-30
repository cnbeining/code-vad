from lab3 import *; import fit as ft
def tempo7(M,worth=.1,start=.003,stop=.006,att=.7,rel=.8,cap=8.,fresh=0.,ff=.15,fr=.02,dead=.05,aoff=0.,aks=1.,rest=None):
    def f(xs):
        ks=[M.kind(x) for x in xs]; n=max(map(len,ks)); K=np.zeros((n,len(ks))); A=np.full((n,len(ks)),-30.); V=np.zeros((n,len(ks)))
        for i,x in enumerate(xs): K[:len(x),i]=ks[i]; A[:len(x),i]=M.active(x)*aks+aoff; V[:len(x),i]=np.minimum(1,x[:,0]/dead) if dead else 1
        now=logistic(A); L=np.full(len(ks),np.log(start/stop) if rest is None else rest); p=np.zeros(len(ks)); o=np.zeros_like(K); fsh=np.ones(len(ks))
        for t in range(n):
            e=np.exp(L); w=worth*(1+fresh*fsh); fsh=fsh*(1-ff*now[t])+fr*(1-now[t])*(1-fsh)
            L=now[t]*V[t]*np.clip(w*K[t],-cap,cap)+np.log(((1-stop)*e+start)/(stop*e+1-start)); v=logistic(L)*now[t]; p=p+np.where(v>p,att,rel)*(v-p); o[t]=p
        return [o[:len(k),i] for i,k in enumerate(ks)]
    return f
S7=dict(S6,hum=.02)
if __name__=="__main__":
    L=Lab(); D=L.D; ft.COLD=.25; M=Model(L.nk,*ext_sets(D,L.nk,S7),nd=8,shrink=.05,alpha=.3); orig=L.probes
    def hang(h): L.probes=lambda pr_,on,off,_=3:orig(pr_,on,off,h)
    hang(1)
    short(L,"dead .05, hang 1",tempo7(M),.8,.06,verbose=True)
    for fr_ in (2,4,8): short(L,f"dead, fresh {fr_}",tempo7(M,fresh=fr_),.8,.06,verbose=fr_>2)
    short(L,f"dead, fresh 4 worth .07",tempo7(M,fresh=4,worth=.07),.8,.06,verbose=True)
    short(L,f"dead, fresh 8 worth .07",tempo7(M,fresh=8,worth=.07),.8,.06,verbose=True)
    short(L,f"dead, fresh 8 worth .05",tempo7(M,fresh=8,worth=.05),.8,.065,verbose=True)
    short(L,f"dead, fresh 8 ff .3 worth .07",tempo7(M,fresh=8,ff=.3,worth=.07),.8,.06,verbose=True)
