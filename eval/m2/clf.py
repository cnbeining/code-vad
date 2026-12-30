"""Closed-form class models and the ridge-logistic control, on per-frame cue matrices."""
from m2eval import *
CLIP=4.0
SPEECH=("voiced","unvoiced","weak"); NON=("noise","impulse","singing","instrumental","nonspeech","quiet")

def classes(B,i,F):
    """class id per frame of headline clip i, from labels and category only plus voicing/llr to split modes"""
    y=B.labels[i][0]; v=F["voicing"]>.4; loud=F["llr"]>1.0; k=B.kind[i]
    out=np.where(y,np.where(~loud,2,np.where(v,0,1)),3)
    neg={"singing":5,"instrumental":6,"nonspeech":7}.get(k,3)
    out=np.where(~y,neg,out); out=np.where(~y&~loud,8,out)
    return out

class Gauss:
    """per-class mean; covariance pooled (LDA) or per class shrunk to pooled (alpha>0). s = lse(speech)-lse(non)."""
    def __init__(s,x,c,w,shrink=.05,alpha=0.,prior="share",diag=False):
        s.mu=w@x/w.sum(); s.sd=np.sqrt(w@(x-s.mu)**2/w.sum())+1e-9; z=np.clip((x-s.mu)/s.sd,-CLIP,CLIP)
        n=x.shape[1]; s.ids=[k for k in range(9) if w[c==k].sum()>1e-3]; W=0; s.m=[];cov=[];pr=[]
        for k in s.ids:
            q=c==k; ww=w[q]/w[q].sum(); m_=ww@z[q]; d=z[q]-m_; S=(d*ww[:,None]).T@d; s.m.append(m_); cov.append(S); pr.append(w[q].sum()); W=W+pr[-1]*S
        W=W/sum(pr); reg=lambda S:(1-shrink)*S+shrink*np.eye(n)*np.trace(S)/n
        s.P=[];s.ld=[]
        for S in cov:
            T=(1-alpha)*W+alpha*S
            if diag: T=np.diag(np.diag(T))
            T=reg(T); s.P.append(np.linalg.inv(T)); s.ld.append(np.linalg.slogdet(T)[1])
        s.pr=np.log(np.array(pr)/sum(pr)) if prior=="share" else np.zeros(len(pr))
    def __call__(s,x):
        z=np.clip((x-s.mu)/s.sd,-CLIP,CLIP); g=[]
        for m_,P,ld,p in zip(s.m,s.P,s.ld,s.pr):
            d=z-m_; g.append(p-.5*ld-.5*np.einsum("ij,jk,ik->i",d,P,d))
        g=np.array(g); sp=np.array([k<3 for k in s.ids])
        lse=lambda a:np.logaddexp.reduce(a,0)
        return lse(g[sp])-lse(g[~sp])

class Ridge:
    """logistic, NLL of env*sigmoid(z); Fisher scoring; ridge to 0"""
    def __init__(s,x,y,w,env,lam=.003):
        s.mu=w@x/w.sum(); s.sd=np.sqrt(w@(x-s.mu)**2/w.sum())+1e-9
        a=np.c_[np.clip((x-s.mu)/s.sd,-CLIP,CLIP),np.ones(len(x))]; t=np.zeros(a.shape[1]); reg=np.r_[np.ones(a.shape[1]-1),0]*lam
        def loss(t):
            z=a@t; return w@np.where(y,np.logaddexp(0,-z),-np.log1p(-env*logistic(z)*(1-1e-9)))+(reg*t*t).sum()
        now=loss(t)
        for _ in range(40):
            p=logistic(a@t); rest=(1-p)/(1-env*p*(1-1e-9))
            g=a.T@(w*np.where(y,p-1,env*p*rest))+2*reg*t; H=(a*(w*env*p*(1-p)*rest)[:,None]).T@a+np.diag(2*reg+1e-9)
            st=np.linalg.solve(H,g); u=1.
            while loss(t-u*st)>now and u>1e-6: u/=2
            t=t-u*st; new=loss(t)
            if now-new<1e-9: break
            now=new
        s.t=t
    def __call__(s,x): return np.clip((x-s.mu)/s.sd,-CLIP,CLIP)@s.t[:-1]+s.t[-1]

def envelope(gate):
    lv=logistic(4*(np.log1p(np.maximum(gate,0))-.6)); e=0;q=0;o=np.zeros(len(gate))
    for t,l in enumerate(lv):
        if l>=e: e=l;q=0
        else:
            q+=1
            if q>5: e=max(e*.65,l)
        o[t]=e
    return o

class Suite:
    """F[clip] = dict of per-frame arrays (cues by name + llr, voicing, gate)"""
    def __init__(s,B,F): s.B=B; s.F=F; s.env={c:envelope(f["llr"]) for c,f in F.items()}
    def X(s,c,cols): return np.stack([s.F[c][n] for n in cols],1)
    def run(s,cols,kind="ridge",name="",**kw):
        B=s.B; ids=[r["clip_id"] for r in B.rec]
        def fit(train):
            W=B.weights(train); x=np.concatenate([s.X(ids[i],cols) for i in train]); w=np.concatenate([np.full(len(B.labels[i][0]),W[i]) for i in train])
            if kind=="ridge": return Ridge(x,np.concatenate([B.labels[i][0] for i in train]),w,np.concatenate([s.env[ids[i]] for i in train]),**kw)
            return Gauss(x,np.concatenate([classes(B,i,s.F[ids[i]]) for i in train]),w,**kw)
        def score(mod,cl): return cu.temporal([mod(s.X(c,cols)) for c in cl],[s.F[c]["llr"] for c in cl])
        return B.nested(fit,score,name=name or kind)
