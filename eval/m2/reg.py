from stats import *
S=suite4(); B=S.B; C=pickle.load(open(m.ROOT/"build/rivals.pkl","rb"))["silero_v5"]; B.nested(lambda t:None,lambda _,ids:[C[c] for c in ids],name="silero_v5")
KB=BASE+I; P1=product(1.,.03,.05); FAST=[f"mf{j}" for j in range(7)]+[f"vf{j}" for j in range(10)]; SLOW=[f"vs{j}" for j in range(10)]; DY=["dyn_mean","dyn_sd","dyn_cross","duty"]; MS=[f"ms{j}" for j in range(10)]
f=lambda nd,sh,al:(lambda x,c,w:SubQDA(x,c,w,nd,sh,al))
for nm,cols in (("KB",KB),("+vf",KB+FAST[7:]),("+vf+vs",KB+FAST[7:]+SLOW),("+vf+vs+dyn",KB+FAST[7:]+SLOW+DY),("+all",KB+ST),("nopatch+vf+vs+dyn",G1+feats.WH+I+FAST[7:]+SLOW+DY),("+all-ms",KB+FAST+SLOW+DY)):
    for nd,sh,al in ((8,.05,.5),(8,.3,.5),(5,.3,.5)): S.run4(cols,ACT,P1,f"{nm} nd{nd} sh{sh}",f(nd,sh,al))
