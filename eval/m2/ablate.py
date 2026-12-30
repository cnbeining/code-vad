"""Leave-one-group-out refits of the shipped recipe, and simpler classifiers on the same cues. Means and covariances: vad-train-ext."""
from fit import *
G={"evidence":[0],"glide":[1],"spread":[2],"phase misfit":[3,4,5],"cepstral speed":[6],"fast cepstral means":range(7,14),"slow centroid/voicing/flux":range(14,17),"slow deviations":range(17,27),"level dynamics":range(27,31),"instantaneous":range(31,36)}
A={"active: drop + rise (level)":[8,9,12],"active: SNR groups":range(4),"active: evidence":range(4,8),"active: voicing":[10,11]}
if __name__=="__main__":
    nc,nk=sizes(); D=load_ext(nc); E=ext_sets(D,nk); dev=cu.Dev(); B=Bench(dev); F=dev_cues(dev,nc); allb=np.concatenate([dev.labels[r["clip_id"]][0] for r in dev.babble])
    def go(name,kd=(),ad=(),talk2=False,**kw):
        k=[i for i in range(nk) if i not in kd]; a=[i for i in range(nc-nk) if i not in ad]; c=(E[1]>=4)*4 if talk2 else E[1]
        M=Model(len(k),E[0][:,k],c,E[2],E[3][:,a],E[4],E[5],**kw); cols=k+[nk+i for i in a]; r=B.nested(lambda t:M,lambda _,ids:temporal([F[q][:,cols] for q in ids],M),quiet=True)
        bab=ev.roc_auc(np.concatenate(temporal([F[q["clip_id"]][:,cols] for q in dev.babble],M)),allb)
        print(f"{name:34s} FA5 {r['fa5']:.4f}@{r['miss5']:.3f} FA1 {r['fa1']:.3f} AUC {r['auc']:.4f} sing {r['singing'][0]:.3f} real {r['real_world'][0]:.3f} babble(15) {bab:.4f} lag {r['on']:.0f}/{r['off']:.0f}",flush=True)
    go("shipped"); go("two classes, 1 axis (hyperplane)",talk2=True,nd=1,alpha=0.); go("8 axes, shared unit covariance",alpha=0.)
    for n,g in G.items(): go("- "+n,kd=set(g))
    for n,g in A.items(): go("- "+n,ad=set(g))
