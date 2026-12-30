"""Model selection without dev: grouped 3-fold cross-validation inside vad-train-ext.

A group (speaker, uploader, artist, synthetic seed) is in one fold. Each fold's model never saw
it, and its tau5/tau1 come from its own training folds, as cv_dev.py does it. Frames are weighted
to a fixed mix of sounds, set once: half talking, half not, about what a general VAD meets."""
from fit import *
MIX={"speech_clean":(.35,.13),"speech_noisy":(.35,.14),"dialogue":(.30,.07),"whisper":(0,.06),"singing":(0,.15),"music":(0,.13),"laughter_nonspeech":(0,.14),"noise_steady":(0,.08),"impulse":(0,.05),"noise_step":(0,.05),"babble":(0,0)}
# whisper has a recall requirement of its own (printed), as in eval/probes.py; it does not set the threshold
def full(nc,jobs=3):
    """every frame of the external clips"""
    p=m.ROOT/f"build/full_{PIN[:8]}_{cue_key()[:8]}_{hashlib.sha256(inspect.getsource(dialogues).encode()).hexdigest()[:6]}.pkl"
    recs=manifest()
    if CACHE and p.exists(): return pickle.load(open(p,"rb"))
    everything=recs; recs=[r for r in recs if r["class_label"] in MIX]
    def one(r): o=dump(wav(r),nc)[:,:nc].copy(); return o,mask(r["speech_segments_ms"],len(o)),mask(r["class_segments_ms"],len(o))
    with ThreadPoolExecutor(jobs) as ex: out=list(ex.map(one,recs))
    dl=dialogues(everything); out+=[(dump(x,nc)[:,:nc].copy(),y,y) for x,y,_ in dl]; recs+=[dict(class_label="dialogue",group_id=g) for *_,g in dl]
    d=dict(x=[o[0] for o in out],y=[o[1] for o in out],c=[o[2] for o in out],label=[r["class_label"] for r in recs],group=[r["group_id"] for r in recs]); pickle.dump(d,open(p,"wb"),protocol=4); return d
def wtau(s,w,q): o=np.argsort(s); c=np.cumsum(w[o]); return s[o][np.searchsorted(c,q*c[-1])]
def wauc(s,y,w):
    o=np.argsort(s,kind="stable"); s,y,w=s[o],y[o],w[o]
    starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]; neg=np.add.reduceat(w*~y,starts); pos=np.add.reduceat(w*y,starts)
    return float((pos*(np.cumsum(neg)-.5*neg)).sum()/pos.sum()/neg.sum())
class ExtVal:
    def __init__(s,nc,nk,share=.5,data=None):
        s.D, s.V = (load_ext(nc), full(nc)) if data is None else data
        s.nk = nk
        s.fv = np.array([fold_of(g) for g in s.V["group"]])
        s.fd = np.array([fold_of(g) for g in s.D["group"]])
        s.idx=[i for i in range(len(s.V["x"])) if int(hashlib.md5(b'v%d'%i).hexdigest(),16)%100<100*share]   # half the clips are enough to compare
        s.w=s.weights(s.idx)
    def weights(s,idx):
        n={}
        for i in idx:
            for v,q in ((1,s.V["y"][i]),(0,~s.V["y"][i])): n[s.V["label"][i],v]=n.get((s.V["label"][i],v),0)+q.sum()
        return [np.where(s.V["y"][i],MIX[s.V["label"][i]][0]/max(n[s.V["label"][i],1],1),MIX[s.V["label"][i]][1]/max(n[s.V["label"][i],0],1)) for i in idx]
    def sub(s,keep):  # training frames of the kept groups
        D=s.D; ok=keep[D["clip"]]; return {**D,"X":D["X"][ok],"y":D["y"][ok],"c":D["c"][ok],"clip":D["clip"][ok]}
    def run(s,make,prob=temporal):
        """make(D)->Model"""
        P=[None]*len(s.idx); T=[None]*len(s.idx)
        y=[s.V["y"][i] for i in s.idx]
        for k in range(3):
            M=make(s.sub(s.fd!=k)); p=[None]*len(s.idx); B=[list(range(a,min(a+150,len(s.idx)))) for a in range(0,len(s.idx),150)]
            for b in B:
                for j,q in zip(b,prob([s.V["x"][s.idx[j]].astype(np.float64) for j in b],M)): p[j]=q
            tr=[j for j in range(len(s.idx)) if s.fv[s.idx[j]]!=k]; S=np.concatenate([p[j][y[j]] for j in tr]); W=np.concatenate([s.w[j][y[j]] for j in tr]); t=(wtau(S,W,.05),wtau(S,W,.01))
            for j in range(len(s.idx)):
                if s.fv[s.idx[j]]==k: P[j]=p[j]; T[j]=t
        return s.metrics(P,T)
    def metrics(s,P,T):
        y=[s.V["y"][i] for i in s.idx]
        S=np.concatenate(P); Y=np.concatenate(y); W=np.concatenate(s.w); h5=np.concatenate([p>=t[0] for p,t in zip(P,T)]); h1=np.concatenate([p>=t[1] for p,t in zip(P,T)]); L=np.repeat([s.V["label"][i] for i in s.idx],[len(q) for q in y])
        r=dict(auc=wauc(S,Y,W),fa5=(W*h5*~Y).sum()/(W*~Y).sum(),miss5=(W*~h5*Y).sum()/(W*Y).sum(),fa1=(W*h1*~Y).sum()/(W*~Y).sum(),miss1=(W*~h1*Y).sum()/(W*Y).sum()); e5=wtau(S[Y],W[Y],.05); r["eq5"]=(W*(S>=e5)*~Y).sum()/(W*~Y).sum()
        r["by"]={c:(h5[(L==c)&~Y].mean() if ((L==c)&~Y).any() else 0) for c in MIX}; r["bys"]={c:1-h5[(L==c)&Y].mean() for c in ("speech_clean","speech_noisy","dialogue","whisper")}
        q=L=="babble"; r["babble"]=wauc(S[q],Y[q],np.ones(q.sum())); rel=[]
        for j,p in enumerate(P):
            if s.V["label"][s.idx[j]] in("speech_clean","speech_noisy"):
                h=p>=T[j][0]
                for t in np.flatnonzero(y[j][:-1]&~y[j][1:]):
                    if h[t] and t+30<len(h) and not y[j][t+1:t+31].any(): q=np.flatnonzero(~h[t+1:t+31]); rel.append(q[0] if len(q) else 30)
        r["rel"]=float(np.mean(rel))*10; return r
    @staticmethod
    def line(n,r): return f"{n:34s} EXT-VAL FA5 {r['fa5']:.4f}@{r['miss5']:.3f} eq {r['eq5']:.4f} FA1 {r['fa1']:.3f}@{r['miss1']:.3f} AUC {r['auc']:.4f} release {r['rel']:.0f} ms | "+" ".join(f"{k[:9]} {v:.3f}" for k,v in r["by"].items())+f" | babble AUC {r['babble']:.4f} whisper recall {1-r['bys']['whisper']:.3f}"
class SubModel(Model):
    def __init__(s,D,nk,nc,kd=(),ad=(),**kw):
        s.kk=[i for i in range(nk) if i not in kd]; s.aa=[i for i in range(nk,nc) if i-nk not in ad]; E=ext_sets(D,nk); super().__init__(len(s.kk),E[0][:,s.kk],*E[1:3],E[3][:,[i-nk for i in s.aa]],*E[4:],**kw); s.cols=s.kk+s.aa
    def kind(s,x): return Model.kind(s,x[:,s.kk])
    def active(s,x): return np.clip((x[:,s.aa]-s.amu)/s.asd,-CLIP,CLIP)@s.w+s.b

