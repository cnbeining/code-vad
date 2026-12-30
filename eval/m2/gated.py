from stats import *
def forward_g(ss,gs,kappa=.4,a01=.01,a10=.02,cap=8.,lo=-1e9,hi=1e9):
    """forward filter whose evidence is weighted by activity g: silence is no evidence"""
    S=pad(ss); G=pad(gs); L=np.full(S.shape[1],np.log(a01/a10)); o=np.zeros_like(S)
    for t in range(len(S)):
        e=np.exp(np.clip(L,-30,30)); L=np.clip(G[t]*np.clip(kappa*S[t],-cap,cap)+np.log(((1-a10)*e+a01)/(a10*e+1-a01)),lo,hi); o[t]=L
    return [o[:len(x),i] for i,x in enumerate(ss)]
def gprod(kap=.4,a01=.01,a10=.02,ks=1.,off=0.,sm=(.7,.8),b=0.,**k):
    def f(ss,aa,cl):
        L=forward_g([s+b for s in ss],[logistic(a) for a in aa],kap,a01,a10,**k); return smooth([logistic(l)*logistic(ks*a+off) for l,a in zip(L,aa)],*sm)
    return f
def sounding(B,i,F):
    """class -1 (left out of the fit) for frames without sound above the noise"""
    c=classes(B,i,F); return np.where((F["llr"]<.5)|(c==8),-1,c)
def drop(make): return lambda x,c,w: make(x[c>=0],c[c>=0],w[c>=0]/w[c>=0].sum())
if __name__=="__main__":
    S=suite4()
    for nm,cols in (("KB",BASE+I),("+all",BASE+I+ST)):
        for cn,cls in (("all frames",classes),("sounding",sounding)):
            for nd,sh in ((5,.3),(8,.05)):
                mk=drop(lambda x,c,w:SubQDA(x,c,w,nd,sh))
                for pn,p in (("k1",gprod(1.,.03,.05)),("k.4",gprod()),("k.1",gprod(.1,.003,.006)),("k.4 ks1.5",gprod(ks=1.5)),("k.4 +1",gprod(off=1.))):
                    S.run4(cols,ACT,p,f"{nm} {cn} nd{nd} {pn}",mk,cls,key=f"{cn}{nd}")
