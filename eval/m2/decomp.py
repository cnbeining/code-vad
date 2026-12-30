from g3_fit import *; import pickle
dev=cu.Dev(); B=Bench(dev); P=ROOT/"build/feat.pkl" if (ROOT:=m.ROOT) else 0
if not P.exists(): pickle.dump(load(dev),open(P,"wb"))
S=Suite(B,pickle.load(open(P,"rb")))
r=S.run(G1+feats.RP+feats.WH,"lda","lda G1+raw patch+wh"); o=r["sys"]
fa=np.concatenate([h&~l[0] for h,l in zip(o["hit5"],B.labels)]); y=np.concatenate([l[0] for l in B.labels]); ms=np.concatenate([~h&l[0] for h,l in zip(o["hit5"],B.labels)])
kd=np.concatenate([[k]*len(l[0]) for k,l in zip(B.kind,B.labels)]); lr=np.concatenate([S.F[r["clip_id"]]["llr"] for r in B.rec])
def edge(l):
    d=np.full(len(l),999); on=np.flatnonzero(l)
    if len(on): d=np.abs(np.arange(len(l))[:,None]-on[None]).min(1)
    return d
ed=np.concatenate([edge(l[0]) for l in B.labels])
print("total FA",fa.sum(),"of",(~y).sum()," miss",ms.sum(),"of",y.sum())
for k in sorted(set(kd)):
    q=kd==k; print(f"{k:14s} neg {(q&~y).sum():6d} FA {fa[q].sum():5d} ({fa[q].sum()/fa.sum():.2f} of all; within 100 ms of speech {(fa&q&(ed<=10)).sum()/max(fa[q].sum(),1):.2f}, 100-300 {(fa&q&(ed>10)&(ed<=30)).sum()/max(fa[q].sum(),1):.2f}) | miss {ms[q].sum():5d} of {(q&y).sum()} ; llr<.5 {(ms&q&(lr<.5)).sum()/max(ms[q].sum(),1):.2f}, <1 {(ms&q&(lr<1)).sum()/max(ms[q].sum(),1):.2f}")
print("per clip FA:"); 
for i in sorted(range(len(B.rec)),key=lambda i:-(o["hit5"][i]&~B.labels[i][0]).sum())[:16]:
    n=(o["hit5"][i]&~B.labels[i][0]).sum(); print(f"  {B.rec[i]['clip_id']:36s} {B.rec[i]['subcategory']:24s} {n:5d} of {(~B.labels[i][0]).sum()}")
