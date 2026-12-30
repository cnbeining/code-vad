#!/usr/bin/env python3
"""Closed-form fit of src/l4/scorer.c: class means and covariances, no descent.

    make dump-cues && .venv/bin/python eval/m2/fit.py            # report on dev
    .venv/bin/python eval/m2/fit.py --export                     # write src/l4/scorer.c
    .venv/bin/python eval/m2/fit.py --no-cache DIR --export-to F # the table from the WAVs alone; dev is not opened

The classes are estimated on /home/beining/data/vad-train-ext only. dev supplies
nothing but thresholds, each fold's from the other four folds."""
import argparse, hashlib, inspect, json, os, pickle, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from m2eval import *
EXT=m.Path("/home/beining/data/vad-train-ext")
DUMP=m.ROOT/"build/dump_cues"; FLAT=m.ROOT/"build/flat"; CLIP=4.0
PIN="bd07a218f8417159957650b2c2d22d398b28c5306e99e2d84fe45f5fee76fdf0"  # manifest_train.jsonl that passed verify_disjoint.py
KINDS=["speech_clean","speech_noisy","speech_reverb","whisper","flat","dialogue","singing","music","laughter_nonspeech","noise_steady","impulse","noise_step","hum"]
# Kind-model weights: talking 0.795, other 0.620; talking prior 56.18%.
SHARE={"speech_clean":.18,"speech_noisy":.2,"speech_reverb":.24,"whisper":.005,"flat":.07,"dialogue":.1,"singing":.12,"music":.1,"laughter_nonspeech":.1,"noise_steady":.14,"impulse":.05,"noise_step":.07,"hum":.04}

CACHE=True

def manifest():
    """the records of vad-train-ext, once its manifest has been checked against PIN"""
    text=(EXT/"manifest_train.jsonl").read_bytes(); dig=hashlib.sha256(text).hexdigest()
    if dig!=PIN: raise SystemExit(f"vad-train-ext manifest is {dig[:12]}, not the pinned {PIN[:12]}: run its verify_disjoint.py, then pin it")
    return [json.loads(l) for l in text.splitlines()]
VERIFIED=set()
def wav(r):
    """samples of one external clip, checked against the manifest on every read"""
    data=(EXT/r["wav_path"]).read_bytes()
    if hashlib.sha256(data).hexdigest()!=r["sha256"]: raise SystemExit("hash mismatch "+r["clip_id"])
    VERIFIED.add(r["clip_id"]); return ev.load_wav(data,dict(r))
def clean_room(scratch):
    """Nothing made earlier is used: the cue extractor is compiled, and the flat-pitch clips and all cues are made again, in `scratch`,
    which must be empty. From here on this process and its workers cannot open build/ or vad-bench."""
    global CACHE,DUMP,FLAT
    scratch=m.Path(scratch).resolve(); scratch.mkdir(parents=True,exist_ok=True)
    if any(scratch.iterdir()): raise SystemExit(f"{scratch} is not empty")
    shut=[str((m.ROOT/"build").resolve()),str(m.Path(ev.DEFAULT_BENCH).resolve())]
    def guard(event,args):
        if event in("open","os.listdir","os.scandir") and args and isinstance(args[0],(str,bytes,m.Path)):
            q=os.path.realpath(os.fsdecode(args[0]))
            if any(q==d or q.startswith(d+"/") for d in shut): raise PermissionError(f"clean room: {q}")
    manifest(); subprocess.run(["make","-s","-C",str(m.ROOT),f"BUILD={scratch}/build",f"{scratch}/build/dump_cues"],check=True)
    CACHE,DUMP,FLAT=False,scratch/"build/dump_cues",scratch/"flat"; sys.addaudithook(guard)
    try: open(m.ROOT/"build/clean-room-control"); raise SystemExit("the guard does not work")
    except PermissionError: pass
    import flat; print(flat.make(FLAT),"flat-pitch clips made; no cache read or written",flush=True)

def cue_key():
    """changes when a cue does, not when the fitted table or the temporal stage does"""
    h=hashlib.sha256()
    for f in sorted((m.ROOT/"src").glob("l[01236]/*.[ch]")): h.update(f.read_bytes())
    return h.hexdigest()
COLD=.25   # share of a class's weight that goes to its cold starts
def sizes(): return tuple(map(int,subprocess.run([DUMP,"--cues"],capture_output=True,check=True,text=True).stdout.split()))
def dump(wave,nc):
    return np.frombuffer(subprocess.run([DUMP],input=np.asarray(wave).astype("<i2").tobytes(),capture_output=True,check=True).stdout,"<f4").reshape(-1,nc+3)
def mask(segs,n): return ev.overlap_us([(int(a*1000),int(b*1000)) for a,b in segs],n)>=5000

def fold_of(g,k=3):
    """external cross-validation fold of a group; synthetic groups end in the id of the speaker they come from"""
    return int(hashlib.md5(g.split("/")[-1].encode()).hexdigest(),16)%k
def dialogues(recs,n=120,read=wav):
    """[(int16 clip, talking frames, group)]: two or three external talkers in turn, 0 to 18 dB apart, short gaps, over a noise
    floor. vad-train-ext has single talkers only, and a quieter second voice is what a drop in level gets wrong."""
    pool={k:[r for r in recs if r["class_label"] in("speech_clean","speech_reverb") and r["snr_db"] is None and fold_of(r["group_id"])==k] for k in range(3)}; out=[]
    for i in range(n):
        g=np.random.default_rng(60000+i); who=[pool[i%3][j] for j in g.choice(len(pool[i%3]),g.integers(2,4),replace=False)]; parts=[]; talk=[]
        x=np.zeros(int(g.uniform(.2,1.5)*16000)); y=np.zeros(len(x),bool); cut=[]
        for r in who:
            w=read(r).astype(np.float64); S=[q for q in r["speech_segments_ms"] if q[1]-q[0]>400]; w/=np.sqrt(np.mean(np.concatenate([w[a*16:b*16] for a,b in S])**2)); cut.append([w[a*16:b*16] for a,b in S]); talk.append(10**(-g.uniform(0,18)/20))
        for turn in range(int(g.integers(5,9))):
            j=turn%len(who); u=cut[j][g.integers(len(cut[j]))][:int(g.uniform(.6,3.5)*16000)]*talk[j]; gap=int(max(0,g.uniform(-.1,.6))*16000); x=np.r_[x,u,np.zeros(gap)]; y=np.r_[y,np.ones(len(u),bool),np.full(gap,gap<3200)]   # gaps under 200 ms are speech, as in the labels
        x=x+np.convolve(g.standard_normal(len(x)),[1,g.uniform(0,.95)],"same")*10**(-g.uniform(15,50)/20); x*=32768*10**(-g.uniform(18,32)/20)/np.sqrt(np.mean(x*x)); m_=len(x)//160
        out.append((np.clip(np.round(x),-32767,32767).astype(np.int16),y[:m_*160].reshape(-1,160).mean(1)>=.5,"dialogue/"+who[0]["group_id"]))
    return out

def training_labels(recs):
    for r in recs:  # a room is a condition of its own
        if r["class_label"].startswith("speech_") and r["subcategory"].endswith("reverberant"): r["class_label"]="speech_reverb"

def cold_start(i,r,x,nc):
    """the same clip as a stream that starts 50..400 ms before one of its sounds, 1 s of it"""
    rng=np.random.default_rng(70000+i); segs=[q for q in r["class_segments_ms"] if q[1]-q[0]>=200]
    if not segs: return None
    q=segs[rng.integers(len(segs))]; lead=int(rng.uniform(50,400)); st=max(q[0]-lead,0); w=x[st*16:st*16+20800]
    if i%2: w=np.r_[np.zeros(16*lead,np.int16),x[q[0]*16:q[0]*16+16000]]; st=q[0]-lead   # out of digital silence
    o=dump(w,nc)[:,:nc]; n=len(o); sh=lambda S:mask([[max(u-st,0),v-st] for u,v in S if v>st],n); return o.copy(),sh(r["speech_segments_ms"])&(np.arange(n)*10>=(q[0]-st if i%2 else 0)),sh(r["class_segments_ms"])

def training_data(recs,out,extra,nc,step,dialogue_frames=None):
    """Append training-only augmentations in the original order. Inputs are consumed."""
    for r,e in list(zip(recs,extra)):
        if e is not None: out.append(e); recs.append({"class_label":r["class_label"],"group_id":r["group_id"],"cold":1})
    for k in range(60):  # steady harmonic hum: mains, motors, fans. No parameter of a probe is copied
        g=np.random.default_rng(80000+k); t=np.arange(64000)/16000; f0=g.uniform(45,240); h=np.arange(1,g.integers(4,20)); a=h**-g.uniform(0,1.5)*g.uniform(.3,1,len(h)); x=(a[:,None]*np.sin(2*np.pi*f0*h[:,None]*t+g.uniform(0,6.28,len(h))[:,None])).sum(0)
        x=x/np.sqrt(np.mean(x*x))+g.standard_normal(len(t))*10**(-g.uniform(5,50)/20); x*=32768*10**(-g.uniform(20,45)/20)
        o=dump(np.clip(x,-32767,32767),nc)[:,:nc]; y=np.zeros(len(o[::step]),bool); out.append((o[::step].copy(),y,~y)); recs.append({"class_label":"hum","group_id":f"hum/{k}"}); out.append((o[:100].copy(),np.zeros(100,bool),np.ones(100,bool))); recs.append({"class_label":"hum","group_id":f"hum/{k}","cold":1})
    flat=json.loads((FLAT/"index.json").read_text()); assert len(flat)==60, "run eval/m2/flat.py"
    for r in flat:  # flat-pitch copies of clean clips
        o=dump(np.load(FLAT/f"{r['k']:03d}.npy"),nc)[:,:nc]; y=mask(r["segs"],len(o))[::step]; out.append((o[::step].copy(),y,y)); recs.append({"class_label":"flat","group_id":"flat/"+r["group"]})
    if dialogue_frames is None:
        dialogue_frames=((dump(x,nc)[:,:nc],y,g) for x,y,g in dialogues([r for r in recs if "wav_path" in r]))
    for o,y,g in dialogue_frames:
        out.append((o[::step].copy(),y[::step],y[::step]))
        recs.append({"class_label":"dialogue","group_id":g})
    d={"X":np.concatenate([o[0] for o in out]),"y":np.concatenate([o[1] for o in out]),"c":np.concatenate([o[2] for o in out]),"clip":np.repeat(np.arange(len(out)),[len(o[1]) for o in out]),
       "label":np.array([r["class_label"] for r in recs]),"group":np.array([r["group_id"] for r in recs]),"cold":np.array(["cold" in r for r in recs]),"digest":PIN,"step":step}
    return d

def load_ext(nc,step=3,jobs=3):
    recs=manifest()   # verified first: a cache is only opened for a dataset known to be the pinned one
    # the key covers this loader and the flat clips: a stale cache once hid a class that had gone missing here
    recipe = (load_ext, training_data, cold_start, training_labels, dialogues)
    key = hashlib.sha256(str(step).encode())
    for fn in recipe:
        key.update(inspect.getsource(fn).encode())
    for path in sorted(FLAT.glob("*")):
        key.update(path.read_bytes())
    own = key.hexdigest()
    p=m.ROOT/f"build/ext_{PIN[:8]}_{cue_key()[:8]}_{own[:8]}.pkl"
    if CACHE and p.exists():
        d=pickle.load(open(p,"rb"))
        if d["digest"]!=PIN: raise SystemExit(f"{p} was made from another manifest")
        return d
    training_labels(recs)
    def one(r):
        x=wav(r); o=dump(x,nc)[:,:nc]; n=len(o); return o[::step].copy(),mask(r["speech_segments_ms"],n)[::step],mask(r["class_segments_ms"],n)[::step]
    def cold(a):
        i,r=a
        return cold_start(i,r,wav(r),nc)
    with ThreadPoolExecutor(jobs) as ex: out=list(ex.map(one,recs)); extra=list(ex.map(cold,enumerate(recs)))
    d=training_data(recs,out,extra,nc,step)
    if CACHE: pickle.dump(d,open(p,"wb"),protocol=4)
    return d

def group_weights(cls,grp,share,cap=8.):
    """each class its share; groups equal within a class, none more than cap times its natural weight"""
    w=np.zeros(len(cls))
    for c,s in share.items():
        q=np.flatnonzero(cls==c)
        if not len(q): continue
        g,inv,n=np.unique(grp[q],return_inverse=True,return_counts=True); v=np.minimum(1/len(g)/n,cap/len(q))[inv]; w[q]=s*v/v.sum()
    return w

def int8_rows(a):
    """per-row symmetric int8: (int8 rows, float32 scales, what the C side multiplies out)"""
    a=np.asarray(a,np.float64); sc=np.maximum(np.abs(a).max(-1),1e-30).astype(np.float32)/np.float32(127)
    q=np.clip(np.round(a/sc[...,None]),-127,127).astype(np.int8); return q,sc,(q.astype(np.float32)*sc[...,None]).astype(np.float64)

class Model:
    """standardise, clip, project on nd discriminants, one full Gaussian per class; plus the active discriminant.
    The projection, centres and whiteners are int8 rows with a float scale each, as src/l4/scorer.c stores them;
    each later stage is fitted on the quantized earlier one"""
    def __init__(s,nk,kx,kc,kw,ax,ay,aw,nd=8,shrink=.05,alpha=.5,talk=6,int8=True):
        s.nk=nk; f=lambda x,w:(w@x/w.sum(),np.sqrt(w@(x-w@x/w.sum())**2/w.sum())+1e-6)
        s.mu,s.sd=f(kx,kw); z=np.clip((kx-s.mu)/s.sd,-CLIP,CLIP); n=z.shape[1]; ids=np.unique(kc); W=np.zeros((n,n)); M=[];P=[]
        for k in ids: q=kc==k; w=kw[q]/kw[q].sum(); mm=w@z[q]; d=z[q]-mm; W+=kw[q].sum()*((d*w[:,None]).T@d); M.append(mm);P.append(kw[q].sum())
        P=np.array(P)/sum(P); W/=kw.sum(); W=(1-shrink)*W+shrink*np.eye(n)*np.trace(W)/n; M=np.array(M); m0=P@M; Bt=((M-m0)*P[:,None]).T@(M-m0)
        L=np.linalg.inv(np.linalg.cholesky(W)); e,U=np.linalg.eigh(L@Bt@L.T); s.A=L.T@U[:,::-1][:,:nd]
        if int8: s.Aq,s.As,s.A=int8_rows(s.A)
        y=z@s.A; s.c=[];s.U=[];s.off=[]; s.talk=int((ids<talk).sum())
        for k,p in zip(ids,P):
            q=kc==k; w=kw[q]/kw[q].sum(); mm=w@y[q]; d=y[q]-mm; S=(1-alpha)*np.eye(y.shape[1])+alpha*((d*w[:,None]).T@d); I=np.linalg.inv(np.linalg.cholesky(S)); s.c.append(mm); s.U.append(I); s.off.append(np.log(p)+np.log(np.diag(I)).sum())
        s.c,s.U,s.off=map(np.array,(s.c,s.U,s.off))
        if int8:
            T=np.tril_indices(nd); s.cq,s.cs,s.c=int8_rows(s.c); s.Uq,s.Us,low=int8_rows([U[T] for U in s.U]); s.U=np.zeros_like(s.U)
            for U,v in zip(s.U,low): U[T]=v
            s.off=np.log(np.array(P))+np.log(np.abs(np.diagonal(s.U,0,1,2))).sum(1)
        s.amu,s.asd=f(ax,aw); z=np.clip((ax-s.amu)/s.asd,-CLIP,CLIP); a1,a0=[aw[q]@z[q]/aw[q].sum() for q in (ay,~ay)]; n=z.shape[1]
        S=sum(((z[q]-mm)*aw[q][:,None]).T@(z[q]-mm) for q,mm in ((ay,a1),(~ay,a0)))/aw.sum(); S=.98*S+.02*np.eye(n)*np.trace(S)/n
        s.w=np.linalg.solve(S,a1-a0); s.b=float(-.5*(a1+a0)@s.w+np.log(aw[ay].sum()/aw[~ay].sum()))
    def logits(s,x):
        y=np.clip((x[:,:s.nk]-s.mu)/s.sd,-CLIP,CLIP)@s.A
        return np.array([o-.5*(((y-c)@U.T)**2).sum(1) for c,U,o in zip(s.c,s.U,s.off)])
    def kind(s,x):
        g = s.logits(x)
        return np.logaddexp.reduce(g[:s.talk], 0) - np.logaddexp.reduce(g[s.talk:], 0)
    def active(s,x): return np.clip((x[:,s.nk:]-s.amu)/s.asd,-CLIP,CLIP)@s.w+s.b

L5=cu.constants("src/l5/temporal.c")
def temporal(xs,M,**over):
    """src/l5/temporal.c on many clips at once; its constants are read from there"""
    c={**L5,**over}; ks=[M.kind(x) for x in xs]; n=max(map(len,ks)); K=np.zeros((n,len(ks))); A=np.full((n,len(ks)),-30.); V=np.zeros((n,len(ks)))
    for i,x in enumerate(xs): K[:len(x),i]=ks[i]; A[:len(x),i]=M.active(x); V[:len(x),i]=np.minimum(1,x[:,0]/c["DEAD"])
    now=logistic(A); L=np.full(len(ks),c["COLD"]); p=np.zeros(len(ks)); fresh=np.ones(len(ks)); o=np.zeros_like(K)
    for t in range(n):
        e=np.exp(L); k=np.clip(c["FRAME_WORTH"]*(1+c["FRESH_BONUS"]*fresh)*K[t],-c["EVIDENCE_MAX"],c["EVIDENCE_MAX"])*now[t]*V[t]
        fresh=fresh*(1-c["FRESH_USED"]*now[t])+c["FRESH_BACK"]*(1-now[t])*(1-fresh); L=k+np.log(((1-c["STOP"])*e+c["START"])/(c["STOP"]*e+1-c["START"]))
        v=logistic(L)*now[t]; p=p+np.where(v>p,c["ATTACK"],c["RELEASE"])*(v-p); o[t]=p
    return [o[:len(k),i] for i,k in enumerate(ks)]

TAIL=9.   # weight of the 100 ms after a word against the rest of the pauses, in the active fit
def since(y,clip):
    """frames of each (subsampled) clip since the last talking one; large before any"""
    n=len(y); i=np.arange(n); f=np.maximum.accumulate(np.where(np.r_[True,clip[1:]!=clip[:-1]],i,0)); last=np.maximum.accumulate(np.where(y,i,-10**6)); return np.where(last>=f,i-last,10**6)
def ext_sets(D,nk,share=SHARE,babble_active=True):
    lab=D["label"][D["clip"]]; grp=D["group"][D["clip"]]; X=D["X"]; on=X[:,0]>np.log1p(.5); talk=np.isin(lab,KINDS[:6])
    cls=np.full(len(lab),-1)
    for i,k in enumerate(KINDS):
        q=lab==k; cls[q&(D["y"] if i<6 else D["c"])&on]=i
    cls[(lab=="speech_noisy")&~D["y"]&on]=9   # noise between the words
    for i,c in enumerate(KINDS):
        if share[c]<=0: cls[cls==i]=-1
    missing=[c for c in KINDS if share[c]>0 and not (cls==KINDS.index(c)).any()]; assert not missing, f"no training frames for {missing}"
    k=cls>=0; name=np.array(KINDS)[cls[k]]; kw=group_weights(name,grp[k],share)
    al=["speech_clean","speech_noisy","speech_reverb","whisper"]+(["dialogue"] if share["dialogue"]>0 else [])+(["babble"] if babble_active else []); a=np.isin(lab,al); aw=group_weights(lab[a],grp[a],{c:1/len(al) for c in al})
    near=since(D["y"],D["clip"])*np.where(D["cold"][D["clip"]],1,D["step"])<=10; aw=aw*np.where(near[a]&~D["y"][a],TAIL,1); aw/=aw.sum()
    co=D["cold"][D["clip"]][k]
    for c in np.unique(cls[k]):  # cold starts: COLD of each class
        q=cls[k]==c; ca,cb=kw[q&co].sum(),kw[q&~co].sum()
        if ca>0 and cb>0: kw[q&co]*=COLD*(ca+cb)/ca; kw[q&~co]*=(1-COLD)*(ca+cb)/cb
    return X[k][:,:nk].astype(np.float64),cls[k],kw,X[a][:,nk:].astype(np.float64),D["y"][a],aw

def dev_cues(dev,nc):
    so=cue_key(); p=m.ROOT/f"build/dev_{so[:8]}.pkl"
    if p.exists(): return pickle.load(open(p,"rb"))
    F={c:dump(w,nc)[:,:nc].astype(np.float64) for c,w in dev.waves.items()}; pickle.dump(F,open(p,"wb"),protocol=4); return F
def report(B,F,fit,name):
    """fit: training clips of dev -> Model. The shipped recipe ignores them"""
    return B.nested(fit,lambda M,ids:temporal([F[c] for c in ids],M),name=name)

def export(M,out=None):
    lit=lambda v:f"{v:.6g}" if any(ch in f"{v:.6g}" for ch in ".e") else f"{v:.6g}.0"
    row=lambda a:"{"+", ".join(lit(float(v))+"f" for v in a)+"}"
    nd=M.A.shape[1]; p=m.ROOT/"src/l4/scorer.c"; s=p.read_text(); a,r=s.split("/* fit.py: begin */\n"); r=r.split("/* fit.py: end */\n")[1]
    t=f"#define DIMS {nd}\n#define CLASSES {len(M.c)}\n#define TALKING {M.talk}\n"
    t+=f"static const float mean[CV_CUES] = {row(np.r_[M.mu,M.amu])};\nstatic const float per_sd[CV_CUES] = {row(np.r_[1/M.sd,1/M.asd])};\n"
    iblock=lambda n,rows:f"static const signed char {n} = {{\n"+"".join("    {"+", ".join(str(int(v)) for v in x)+"},\n" for x in rows)+"};\n"
    t+=f"static const float axis_scale[CV_KIND_CUES] = {row(M.As)};\n"+iblock("axis[CV_KIND_CUES][DIMS]",M.Aq)
    t+=f"static const float centre_scale[CLASSES] = {row(M.cs)};\n"+iblock("centre[CLASSES][DIMS]",M.cq)
    t+=f"static const float whiten_scale[CLASSES] = {row(M.Us)};\n"+iblock("whiten[CLASSES][DIMS * (DIMS + 1) / 2]",M.Uq)
    t+=f"static const float offset[CLASSES] = {row(M.off)};\nstatic const float active[CV_CUES - CV_KIND_CUES] = {row(M.w)};\n#define ACTIVE_BIAS {lit(M.b)}f\n"
    (m.Path(out) if out else p).write_text(a+"/* fit.py: begin */\n"+t+"/* fit.py: end */\n"+r)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--export",action="store_true",help="write src/l4/scorer.c")
    ap.add_argument("--export-to",metavar="FILE",help="write it here instead"); ap.add_argument("--no-cache",metavar="DIR",help="rebuild everything in this empty directory, without a dev report"); a=ap.parse_args()
    if a.no_cache: clean_room(a.no_cache)
    nc,nk=sizes(); D=load_ext(nc); M=Model(nk,*ext_sets(D,nk)); print("vad-train-ext manifest",D["digest"],"|",len(VERIFIED),"WAVs verified |",len(D["y"]),"frames")
    if a.export or a.export_to: export(M,a.export_to)
    if not a.no_cache:
        dev=cu.Dev(); B=Bench(dev); r=report(B,dev_cues(dev,nc),lambda tr:M,"external fit, dev held out"); print("tau5 by fold"," ".join(f"{t:.4f}" for t in r["sys"]["tau5"]))
