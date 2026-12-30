from fit import *
import fit as ft
nc,nk=sizes(); D=load_ext(nc); dev=cu.Dev(); B=Bench(dev); F=dev_cues(dev,nc); res=[]
lab=D["label"][D["clip"]]; grp=D["group"][D["clip"]]; X=D["X"]; y=D["y"]; cc=D["c"]; ev0=X[:,0]; voi=X[:,nk-2]>.4; src=np.array([g.split(":")[0] for g in D["group"]])[D["clip"]]
AS=ext_sets(D,nk)[3:]
def kset(sh,split=False,on=.5,srcsplit=False,talk_on=None):
    """returns kx, class ids (talking first), weights, number of talking classes"""
    q_on=ev0>np.log1p(on); t_on=q_on if talk_on is None else ev0>np.log1p(talk_on); names=[];cls=np.full(len(lab),-1); w=np.zeros(len(lab))
    def add(n,q,s):
        q=q&(cls<0); 
        if q.sum()<200: return
        cls[q]=len(names); names.append(n); w[q]=group_weights(np.full(q.sum(),n),grp[q],{n:s})
    for k in KINDS[:3]:
        q=(lab==k)&y&t_on
        if split: a=(q&voi).sum()/q.sum(); add(k+"_v",q&voi,sh[k]*a); add(k+"_u",q&~voi,sh[k]*(1-a))
        else: add(k,q,sh[k])
    nt=len(names)
    for k in KINDS[3:]:
        q=(lab==k)&cc&q_on; q|=(k=="noise_steady")&(lab=="speech_noisy")&~y&q_on
        S=np.unique(src[q]) if srcsplit else [None]
        for s_ in S: qq=q if s_ is None else q&(src==s_); add(f"{k}/{s_}",qq,sh[k]/len(S))
    k=cls>=0; return X[k][:,:nk].astype(float),cls[k],w[k]/w[k].sum(),nt
def go(name,ks,nd,sh=.05,al=.75,**tk):
    M=Model(nk,*ks[:3],*AS,nd=nd,shrink=sh,alpha=al,talk=ks[3]); r=report(B,F,M,name,**tk); res.append((r["eq5"],r["auc"],name)); return M
base=kset(SHARE)
for sh,al in ((.01,.75),(.05,1.),(.05,.5)): go(f"9cls nd8 sh{sh} al{al}",base,8,sh,al)
sp=kset(SHARE,True); go("voiced split nd8",sp,8); go("voiced split nd11",sp,11)
ss=kset(SHARE,True,srcsplit=True); print(ss[1].max()+1,"classes"); go("split+src nd8",ss,8); go("split+src nd12",ss,12)
S2=dict(SHARE,noise_steady=.2,noise_step=.08); n2=kset(S2,True); go("noise .2 split nd11",n2,11)
S3_=dict(SHARE,whisper=.03); go("whisper .03 split nd11",kset(S3_,True),11)
S5=dict(SHARE,whisper=.03,noise_steady=.2,noise_step=.08); go("whisper .03 noise .2 split nd11",kset(S5,True),11); go("  src split nd12",kset(S5,True,srcsplit=True),12)
for on in (.2,1.): go(f"on {on} split nd11",kset(SHARE,True,on),11)
for w_,a_,b_ in ((.05,.003,.006),(.2,.003,.006),(.1,.001,.002),(.1,.01,.02)): go(f"split nd11 worth {w_} {a_}/{b_}",sp,11,worth=w_,start=a_,stop=b_)
for ks,of in ((1.3,0),(1.6,0),(1.3,1),(1,-1)): go(f"split nd11 act*{ks}+{of}",sp,11,aks=ks,aoff=of)
print("\nby matched:"); [print(f"{a:.4f} {b:.4f} {n}") for a,b,n in sorted(res)]
