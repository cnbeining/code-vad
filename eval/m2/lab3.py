from lab1 import *
class ActQ:
    """active as two full Gaussians"""
    def __init__(s,x,y,w,al=.5):
        s.mu=w@x/w.sum(); s.sd=np.sqrt(w@(x-s.mu)**2/w.sum())+1e-6; z=np.clip((x-s.mu)/s.sd,-CLIP,CLIP); s.g=[]; cov=[];mm=[];n=z.shape[1]
        for q in (y,~y): v=w[q]/w[q].sum(); a=v@z[q]; d=z[q]-a; mm.append(a); cov.append((d*v[:,None]).T@d)
        P=.5*(cov[0]+cov[1])
        for a,C in zip(mm,cov): S=.97*((1-al)*P+al*C)+.03*np.eye(n)*np.trace(P)/n; s.g.append((a,np.linalg.inv(S),-.5*np.linalg.slogdet(S)[1]))
        s.b=np.log(w[y].sum()/w[~y].sum())
    def __call__(s,x):
        x=x[:,-len(s.mu):]; z=np.clip((x-s.mu)/s.sd,-CLIP,CLIP); f=[l-.5*np.einsum("ij,jk,ik->i",z-a,P,z-a) for a,P,l in s.g]; return f[0]-f[1]+s.b
def active_set(D,nk,share):
    lab=D["label"][D["clip"]]; grp=D["group"][D["clip"]]; a=np.isin(lab,[k for k in share if share[k]>0]); return D["X"][a][:,nk:].astype(float),D["y"][a],group_weights(lab[a],grp[a],{k:v for k,v in share.items() if v>0})
def tempo3(M,worth=.1,start=.003,stop=.006,aks=1.,aoff=0.,att=.7,rel=.8,cap=8.,gate="now",act=None,lo=-1e9):
    act=act or M.active
    def f(xs):
        ks=[M.kind(x) for x in xs]; as_=[act(x)*aks+aoff for x in xs]; n=max(map(len,ks)); K=np.zeros((n,len(ks))); A=np.full((n,len(ks)),-30.)
        for i in range(len(xs)): K[:len(ks[i]),i]=ks[i]; A[:len(ks[i]),i]=as_[i]
        now=logistic(A); H=now if gate=="now" else np.maximum(2*now-1,0) if gate=="half" else now**2
        L=np.full(len(ks),np.log(start/stop)); p=np.zeros(len(ks)); o=np.zeros_like(K); T1,T2=(1-stop),(1-start)
        for t in range(n):
            e=np.exp(L); L=np.maximum(H[t]*np.clip(worth*K[t],-cap,cap)+np.log((T1*e+start)/(stop*e+T2)),lo); v=logistic(L)*now[t]; p=p+np.where(v>p,att,rel)*(v-p); o[t]=p
        return [o[:len(k),i] for i,k in enumerate(ks)]
    return f
def short(L,name,prob,ratio=.6,on=None,verbose=False):
    r,q,b=L.trial(name,prob,ratio,False,on); fam={}
    for k in b: fam[k[:2]]=fam.get(k[:2],0)+1
    print(f"{name:44s} FA5 {r['fa5']:.4f}@{r['miss5']:.3f} eq {r['eq5']:.4f} FA1 {r['fa1']:.3f} AUC {r['auc']:.4f} sing {r['singing'][0]:.3f} stdy {r['steady_noise'][0]:.3f} real {r['real_world'][0]:.3f} nons {r['nonspeech'][0]:.3f} bab {r['bab']:.3f} lag {r['on']:.0f}/{r['off']:.0f} tau {np.mean(r['sys']['tau5']):.3f} | {len(b)} reg {fam} wh {q['P4 whisper 10 dB: recall at tau5'][0]:.2f} hissP2 {q['P2 hiss -70 20 s: first decision ms'][0]:.0f} FA10dB {q['P4 original 10 dB: decision FA'][0]:.3f} clk {q['P5 clicks that trigger, of 720'][0]:.0f} step {sum(v[0] for k,v in q.items() if k.startswith('P6')):.0f}",flush=True)
    if verbose: print("     "+"; ".join(f"{k} {v[0]:.3g}->{v[1]:.3g}" for k,v in b.items()),flush=True)
    return r,q,b
S6=dict(S5,flat=.03)
if __name__=="__main__":
    L=Lab(); D=L.D; E=ext_sets(D,L.nk,S6); AS={}
    AS["bab .25"]=active_set(D,L.nk,dict(speech_clean=.25,speech_noisy=.25,whisper=.25,babble=.25)); AS["bab .1"]=active_set(D,L.nk,dict(speech_clean=.3,speech_noisy=.4,whisper=.2,babble=.1)); AS["bab 0"]=active_set(D,L.nk,dict(speech_clean=.35,speech_noisy=.45,whisper=.2,babble=0))
    for n,a in AS.items():
        M=Model(L.nk,*E[:3],*a,nd=8,shrink=.05,alpha=.3)
        if n!="bab .25": short(L,f"{n} lin",tempo3(M))
        for lo in ((-3,-4) if n=="bab .1" else (-3.5,)): short(L,f"{n} lin lo{lo}",tempo3(M,lo=lo))
        for al in (.3,.8):
            Q=ActQ(*a,al); short(L,f"{n} quad{al} lo-3.5",tempo3(M,lo=-3.5,act=Q)); short(L,f"{n} quad{al}*.6 lo-3.5",tempo3(M,lo=-3.5,act=Q,aks=.6))
