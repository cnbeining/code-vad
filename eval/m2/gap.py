from two import *
S=suite3(); B=S.B
class In:  # in-sample control: same model fitted on every fold, thresholds in sample
    pass
fold=B.fold.copy()
for kn,kw in (("lda",{}),("qda.3",dict(alpha=.3,shrink=.1))):
    for ks,off in ((1,0),(1.5,0),(2,0),(2,1),(3,1)):
        r=S.run3(BASE+I,ACT,product(1.,.03,.05,ks=ks,off=off),f"{kn} k1 .03/.05 act*{ks}+{off}",kw)
    B2=S.B; full=list(range(len(B.rec))); old=S.B.nested
    ids=[r["clip_id"] for r in B.rec]; W=B.weights(full); x=np.concatenate([S.X(c,BASE+I) for c in ids]); w=np.concatenate([np.full(len(l[0]),W[i]) for i,l in enumerate(B.labels)])
    mod=(Gauss(x,np.concatenate([classes(B,i,S.F[c]) for i,c in enumerate(ids)]),w,**kw),S.fit_act(full,ACT))
    p=product(1.,.03,.05)([mod[0](S.X(c,BASE+I)) for c in ids],[mod[1](S.X(c,ACT)) for c in ids],ids)
    s=np.concatenate(p); y=np.concatenate([l[0] for l in B.labels]); t5=ev.tau_at_miss(s,y,5,False)
    print(f"   {kn} IN-SAMPLE (optimistic, diagnostic only) FA5 {(s[~y]>=t5).mean():.4f} AUC {ev.roc_auc(s,y):.4f}")
