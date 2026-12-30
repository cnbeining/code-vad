from lab3 import *
L=Lab(); D=L.D; M=Model(L.nk,*ext_sets(D,L.nk,S6),nd=8,shrink=.05,alpha=.3); d=L.data
N=["evidence","glide","variation","flux","persist","held","spread","mv4","mv8","mv17","plateau","run","misfit","misfit_in","fit","flat","speed_c","coher","bright"]+[f"mf{i}" for i in range(1,8)]+[f"ms{i}" for i in range(1,8)]+["ms_cen","ms_voi","ms_flux"]+[f"sf{i}" for i in range(1,8)]+["sf_cen","sf_voi","sf_flux"]+[f"ss{i}" for i in range(1,8)]+["ss_cen","ss_voi","ss_flux","depth","depth_sp","cross","duty","snr","snr_hi","speed","voicing","peaked"]
utts=[]
for i in d.clean: s,e=d.recs[i]["speech_us"][0]; a,b=s//10000,e//10000; utts.append(d.waves[i][a*160:b*160])
def mk(sec,amp): 
    out=[]
    for j,u in enumerate(utts):
        lead=int(sec*16000); noise=np.random.default_rng(300+j).standard_normal(30*16000+len(u)); out.append(pr.clip(np.r_[np.zeros(lead),u.astype(float)]+amp*noise[30*16000-lead:]))
    return out
amp=32768*10**(-70/20)
for nm,sec,a in (("zeros 5",5,0),("hiss .5",.5,amp),("hiss 20",20,amp)):
    X=L.cues(mk(sec,a)); n=int(sec*100); w=np.concatenate([x[n+3:n+30] for x in X]); s=M.kind(w); act=M.active(w); pre=np.concatenate([x[max(0,n-100):n] for x in X])
    print(f"\n{nm}: kind over first 30-300 ms med {np.median(s):.1f}, active {np.median(act):.1f}; before: kind {np.median(M.kind(pre)):.1f} active {np.median(M.active(pre)):.1f} evidence {pre[:,0].mean():.3f}")
    dl=[]
    for k in range(L.nk): q=w.copy(); q[:,k]=M.mu[k]; dl.append(np.mean(M.kind(q)-s))
    for k in np.argsort(dl)[::-1][:9]: print(f"   {N[k]:10s} pulls down by {dl[k]:5.1f}   value {w[:,k].mean():8.2f} neutral {M.mu[k]:8.2f} sd {M.sd[k]:.2f}  just before {pre[:,k].mean():.2f}")
