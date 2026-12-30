from fit import *
nc,nk=sizes(); D=load_ext(nc); dev=cu.Dev(); B=Bench(dev); F=dev_cues(dev,nc); res=[]
S5=dict(SHARE,whisper=.05,noise_steady=.14,noise_step=.07); E=ext_sets(D,nk,S5)
G={"evidence":[0],"glide":[1],"variation":[2],"flux":[3],"persist":[4],"held":[5],"spread":[6],"moves":[7,8,9],"plateau/run/flat":[10,11,15],"misfit":[12,13,14],"speed_ctx":[16],"coherence":[17],"bright":[18],
   "mean fast":range(19,26),"mean slow cep":range(26,33),"mean slow cen/voic/flux":range(33,36),"sd fast":range(36,46),"sd slow":range(46,56),"dynamics":range(56,60),"inst":range(60,65)}
assert nk==65
class Sub(Model):
    def __init__(s,keep,*a,**k): s.keep=np.array(keep); super().__init__(len(s.keep),a[0][:,s.keep],*a[1:],**k); 
    def kind(s,x): return Model.kind(s,x[:,s.keep])
    def active(s,x): return np.clip((x[:,nk:]-s.amu)/s.asd,-CLIP,CLIP)@s.w+s.b
def go(name,drop_,nd=8,sh=.05,al=.5,**tk):
    keep=[i for i in range(nk) if i not in {j for g in drop_ for j in G[g]}]; r=report(B,F,Sub(keep,*E,nd=nd,shrink=sh,alpha=al),name,quiet=True,**tk); res.append((r["eq5"],r["fa5"],r["miss5"],r["auc"],r["singing"][0],r["bab"],r["off"],f"{name} ({len(keep)})")); print("%.4f fa5 %.4f@%.3f auc %.4f sing %.3f bab %.3f off %3.0f %s"%res[-1],flush=True); return keep
go("all",[]); go("all al.3",[],al=.3)
for g in G: go("- "+g,[g])
C=["mean fast","mean slow cep"]; go("- cep means",C); go("- all means",C+["mean slow cen/voic/flux"]); go("- cep means - bright",C+["bright"]); go("- all means, inst",C+["mean slow cen/voic/flux","inst"]); go("- mean slow, inst",["mean slow cep","inst"])
