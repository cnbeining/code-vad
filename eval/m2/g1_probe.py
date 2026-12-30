import m2lib as m, numpy as np, time


# sanity: synthetic tone complexes, integer lag against phase F0
SR,N,H=16000,512,160
def lattice(d, nh=8, wpow=2, white=True, prev=None):
    """phase-vocoder harmonic lattice around the integer-lag pitch of each frame"""
    X=d["X"]; T=len(X); P=np.abs(X)**2
    f0=SR/np.maximum(d["lag"],38.0)
    Xp=np.vstack([np.zeros((1,257),complex),X[:-1]])
    C=X*np.conj(Xp)
    rows=np.arange(T)
    fh=np.zeros((T,nh)); w=np.zeros((T,nh))
    cs=np.cumsum(np.c_[np.zeros(T),P],1)
    for h in range(1,nh+1):
        k0=np.rint(h*f0*N/SR).astype(int)
        cand=np.clip(k0[:,None]+np.array([-1,0,1]),1,255)
        k=cand[rows,np.argmax(P[rows[:,None],cand],1)]
        ph=np.angle(C[rows,k])-2*np.pi*k*H/N
        ph=(ph+np.pi)%(2*np.pi)-np.pi
        fh[:,h-1]=k*SR/N+SR/(2*np.pi*H)*ph
        ww=P[rows,k]
        if white:
            lo=np.maximum(k-8,0);hi=np.minimum(k+9,257)
            ww=ww/((cs[rows,hi]-cs[rows,lo])/(hi-lo)+1e-20)
        w[:,h-1]=h**wpow*ww*(h*f0<4000)
    s=w.sum(1)+1e-20
    r=fh/np.arange(1,nh+1)
    F=(w*r).sum(1)/s
    # one robust pass: drop harmonics more than 6 % from the first estimate
    ok=np.abs(r-f0[:,None])<0.06*f0[:,None]
    w2=w*ok; s2=w2.sum(1)+1e-20; F2=np.where(ok.any(1),(w2*r).sum(1)/s2,f0)
    R=np.sqrt((w*(r-F2[:,None])**2).sum(1)/s)/F2*1200/np.log(2)   # cents
    Ri=np.sqrt((w2*(r-F2[:,None])**2).sum(1)/s2)/F2*1200/np.log(2)
    return F,F2,R,Ri,ok.mean(1)
if __name__=="__main__":
    m.build_raw(); dev = m.cu.Dev(); D={c:m.raw(w) for c,w in dev.waves.items()}
    t=np.arange(SR*4)/SR; rng=np.random.default_rng(0)
    for name,f in (("steady 220.7",220.7+0*t),("vibrato 6Hz 50c",220*2**(50/1200*np.sin(2*np.pi*6*t))),("fall 200->120 in 4s",200-20*t),("fall 220->120 /s", 220-100*(t%1))):
        ph=2*np.pi*np.cumsum(f)/SR
        x=sum(np.sin(k*ph)/k for k in range(1,16))*3000+rng.standard_normal(len(t))*30
        d=m.raw(np.clip(x,-32767,32767)); F,F2,R,Ri,ok=lattice(d)
        c=(np.arange(len(F))+1)*160-256-80; c=np.clip(c,0,len(t)-1)
        e=1200*np.log2(F2/f[c]); el=1200*np.log2(16000/np.maximum(d["lag"],38)/f[c]); g=slice(20,380)
        print(f"{name:22s} phase F0 |err| med {np.median(abs(e[g])):.2f} p90 {np.percentile(abs(e[g]),90):.1f} c; lag med {np.median(abs(el[g])):.1f} p90 {np.percentile(abs(el[g]),90):.1f} c; R {np.median(R[g]):.1f} glide {d['glide'][g].mean():.2f} held {d['held'][g].mean():.2f}")
    G={}
    for r in dev.records+dev.babble:
        c=r["clip_id"]; d=D[c]; y,ig=dev.labels[c]
        F,F2,R,Ri,ok=lattice(d)
        v=(d["voicing"]>0.4)&(d["llr"]>1)
        k=m.kind(r); sel=v&(y if k in("clean_speech","steady_noise","babble","real_world") else ~y)
        G.setdefault(k,[]).append(np.c_[R,Ri,ok,d["voicing"],np.r_[0,1200*np.diff(np.log2(np.maximum(F2,1)))]][sel])
    for k,v in G.items():
        a=np.concatenate(v); print(f"{k:14s} n={len(a):6d} R {np.percentile(a[:,0],[25,50,75]).round(0)} Ri {np.percentile(a[:,1],[25,50,75]).round(1)} ok {a[:,2].mean():.2f} voicing {np.median(a[:,3]):.2f} |dF| cents/frame {np.percentile(abs(a[:,4]),[25,50,75]).round(1)}")
