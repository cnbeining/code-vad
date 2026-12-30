from clf import *; import feats, time
dev=cu.Dev(); B=Bench(dev); names=cu.cue_names(); F={}
t=time.time()
for c,w in dev.waves.items():
    q=cu.dump(w,len(names))[0]; d=m.raw(w); f=dict(zip(names,q.T)); f.update(feats.pitch_cues(d)); f["llr"]=d["llr"]; f["voicing"]=d["voicing"]; F[c]=f
print("features",round(time.time()-t,1),"s"); S=Suite(B,F)
NP=["evidence","variation","flux","persist","spread"]; OLD=NP+["glide","held"]; NEW=["D4","D8","D17","plateau","runlen","R","Ri","ok","mono"]
for k,kw in (("ridge",{}),("lda",{}),("qda",dict(alpha=.5))):
    S.run(NP,k,f"{k} no pitch-motion cue",**kw) if k!="qda" else S.run(NP,"g",f"{k} no pitch-motion cue",**kw)
    S.run(OLD,k,f"{k} old glide+held",**kw); S.run(NP+NEW,k,f"{k} phase cues, no glide/held",**kw); S.run(OLD+NEW,k,f"{k} both",**kw)
