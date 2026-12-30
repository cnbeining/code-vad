from fit import *; import time
t=time.time(); nc,nk=sizes(); D=load_ext(nc); print("ext frames",len(D["y"]),D["X"].nbytes>>20,"MiB",round(time.time()-t),"s; finite",np.isfinite(D["X"]).all()); dev=cu.Dev(); B=Bench(dev); F=dev_cues(dev,nc)
E=ext_sets(D,nk); print("kind frames per class",np.bincount(E[1]))
for nd in (5,8):
    for sh in (.05,.2): report(B,F,Model(nk,*E,nd=nd,shrink=sh),f"EXT only nd{nd} sh{sh}")
# dev folds, C cues, same classes as the Python prototype
ids=[r["clip_id"] for r in B.rec]; KC={"singing":3,"instrumental":4,"nonspeech":5}
def devset(train):
    W=B.weights(train); kx,kc,kw,ax,ay,aw=[],[],[],[],[],[]
    for i in train:
        x=F[ids[i]]; y=B.labels[i][0]; on=x[:,0]>np.log1p(.5); v=x[:,CV]>.4; c=np.where(y,np.where(v,0,1),KC.get(B.kind[i],6)); kx.append(x[on,:nk]);kc.append(c[on]);kw.append(np.full(on.sum(),W[i]))
        if y.any(): ax.append(x[:,nk:]);ay.append(y);aw.append(np.full(len(y),W[i]))
    j=np.concatenate; kw=j(kw);aw=j(aw); return j(kx),j(kc),kw/kw.sum(),j(ax),j(ay),aw/aw.sum()
CV=nk-2
report(B,F,lambda tr:Model(nk,*devset(tr),nd=5,shrink=.1,alpha=.5),"DEV folds only nd5")
def both(tr,lam=.5,nd=8,sh=.1):
    d=devset(tr); dc=np.where(d[1]<2,20+d[1],d[1]); dc=np.where(dc>=20,9+d[1],dc)  # dev talking classes kept separate
    c=np.r_[E[1],dc]; c=np.where(c>=9,c-9-2,c); return Model(nk,np.r_[E[0],d[0]],c,np.r_[(1-lam)*E[2],lam*d[2]],np.r_[E[3],d[3]],np.r_[E[4],d[4]],np.r_[(1-lam)*E[5],lam*d[5]],nd=nd,shrink=sh)
for lam in (.3,.6): report(B,F,lambda tr:both(tr,lam),f"EXT + DEV folds ({lam}) nd8")
