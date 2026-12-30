from stats import *
S=suite4(); B=S.B; KC=BASE+I+ST; mk=lambda x,c,w:SubQDA(x,c,w,5,.3)
keep={}
def comb(ss,aa,cl):
    L=forward(ss,1.,.03,.05); p=smooth([logistic(l)*logistic(a) for l,a in zip(L,aa)])
    for c,s,l,a in zip(cl,ss,L,aa): keep.setdefault(c,[]).append((s,l,a))
    return p
r=S.run4(KC,ACT,comb,"all nd5",mk); o=r["sys"]
ids=[r["clip_id"] for r in B.rec]; rows=[]
for i,c in enumerate(ids):
    y=B.labels[i][0]; k=B.fold[i]; s,l,a=keep[c][k]; hit=o["hit5"][i]; seg=np.zeros((len(y),2),int); st=0
    d=np.diff(np.r_[0,y.astype(int),0]); on=np.flatnonzero(d==1); of=np.flatnonzero(d==-1)
    for u,v in zip(on,of): seg[u:v,0]=np.arange(v-u); seg[u:v,1]=np.arange(v-u)[::-1]
    for t in np.flatnonzero(y): rows.append((B.kind[i],hit[t],seg[t,0],seg[t,1],l[t],a[t],s[t],i,t,S.F[c]["llr"][t],S.F[c]["a_drop"][t]))
K=np.array([x[0] for x in rows]); A=np.array([[float(q) for q in x[1:]] for x in rows]); ms=A[:,0]==0
for k in ("clean_speech","steady_noise","real_world"):
    q=(K==k)&ms; n=q.sum(); z=A[q]
    print(f"{k:13s} misses {n}: first 100 ms of a segment {(z[:,1]<10).mean():.2f}, last 100 ms {(z[:,2]<10).mean():.2f}, inside {((z[:,1]>=10)&(z[:,2]>=10)).mean():.2f} | kind log-odds<0 {(z[:,3]<0).mean():.2f}, activity<0 {(z[:,4]<0).mean():.2f}, both {((z[:,3]<0)&(z[:,4]<0)).mean():.2f} | drop<-15dB {(z[:,9]<-15).mean():.2f} | frames<2s into clip {(z[:,7]<200).mean():.2f}")
    h=(K==k)&~ms; z=A[h]; print(f"              hits: kind med {np.median(z[:,3]):.1f} act med {np.median(z[:,4]):.1f}; inside-miss share by clip:",{int(i):int(((A[:,6]==i)&q).sum()) for i in np.unique(A[q][:,6])} if k=="real_world" else "")
