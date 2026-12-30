from lab7 import *
G={"evidence":[0],"glide":[1],"variation":[2],"flux":[3],"persist":[4],"held":[5],"spread":[6],"moves":[7,8,9],"plateau/run/flat":[10,11,15],"misfit":[12,13,14],"speed_ctx":[16],"coherence":[17],"bright":[18],
   "mean fast":range(19,26),"mean slow cep":range(26,33),"mean slow cen/voic/flux":range(33,36),"sd fast":range(36,46),"sd slow":range(46,56),"dynamics":range(56,60),"inst":range(60,65)}
class Keep(Model):
    def __init__(s,keep,E,**k): s.keep=np.array(keep); super().__init__(len(keep),E[0][:,s.keep],*E[1:],**k)
    def kind(s,x): return Model.kind(s,x[:,s.keep])
    def active(s,x): q,s.nk=s.nk,65; r=Model.active(s,x); s.nk=q; return r
if __name__=="__main__":
    dev=cu.Dev(); B=Bench(dev); nc,nk=sizes(); D=load_ext(nc); F=dev_cues(dev,nc); ft.COLD=.25; E=ext_sets(D,nk,S7); tk=dict(fresh=4,worth=.07)
    def score(drop,nd=8,al=.3,sh=.05,show=None):
        keep=[i for i in range(nk) if not any(i in G[g] for g in drop)]; f=tempo7(Keep(keep,E,nd=nd,alpha=al,shrink=sh),**tk); r=B.nested(lambda t:None,lambda _,ids:f([F[c] for c in ids]),quiet=True)
        if show: print(f"{show} ({len(keep)} cues) FA5 {r['fa5']:.4f}@{r['miss5']:.3f} eq {r['eq5']:.4f} FA1 {r['fa1']:.3f} AUC {r['auc']:.4f} sing {r['singing'][0]:.3f} bab {r['bab']:.3f} lag {r['on']:.0f}/{r['off']:.0f}",flush=True)
        return r["eq5"]+.02*r["eq1"]+.5*(1-r["auc"])   # FA@5 first, with some weight on the strict end and the ranking
    cur=[]; best=score([],show="all")
    for _ in range(10):
        v,g=min((score(cur+[g]),g) for g in G if g not in cur)
        if v>best+.0012: break
        cur.append(g); best=min(best,v); score(cur,show=f"- {g}")
    print("dropped",cur)
    for nd in (5,6,8,10):
        for al in (.2,.35): score(cur,nd,al,show=f"nd{nd} al{al}")
