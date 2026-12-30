from clf import *; import feats, pickle, os, sys
NP=["evidence","variation","flux","persist","spread"]; OLD=NP+["glide","held"]; NEW=["D4","D8","D17","plateau","runlen","R","Ri","ok","mono"]; G1=OLD+NEW
def load(dev):
    names=cu.cue_names(); F={}
    for c,w in dev.waves.items():
        q=cu.dump(w,len(names))[0]; d=m.raw(w); f=dict(zip(names,q.T)); f.update(feats.pitch_cues(d)); f.update(feats.patches(d)); f["llr"]=d["llr"]; f["voicing"]=d["voicing"]; F[c]=f
    return F
if __name__=="__main__":
    dev=cu.Dev(); B=Bench(dev); S=Suite(B,load(dev)); R,W,I,s=feats.RP,feats.WH,feats.INST,feats.SP
    for k,kw in (("lda",{}),("qda",dict(alpha=.3,shrink=.1)),("ridge",{})):
        for n,c in (("G1",G1),("G1+raw patch",G1+R),("G1+snr patch",G1+s),("G1+whisper",G1+W),("G1+inst",G1+I),("G1+wh+inst",G1+W+I),("G1+snr patch+wh+inst",G1+s+W+I),("all",G1+R+s+W+I)):
            S.run(c,k,f"{k} {n} ({len(c)})",**kw)
