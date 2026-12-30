from gated import *
S=suite4(); ALL=BASE+I+ST; res=[]
def go(name,cols,mk,p,cls=sounding,key=None):
    r=S.run4(cols,ACT,p,name,drop(mk),cls,key=key or name.split("|")[0]); res.append((r["eq5"],r["fa5"],r["miss5"],r["auc"],name)); return r
g=lambda k,a,b,**kw:gprod(k,a,b,**kw)
for sh in (.1,.3,.6): 
    for nd in (3,4,5,6): go(f"sq{nd} sh{sh}| k.1",ALL,lambda x,c,w:SubQDA(x,c,w,nd,sh),g(.1,.003,.006))
for sh in (.1,.3,.6): go(f"lda sh{sh}| k.1",ALL,lambda x,c,w:Gauss(x,c,w,shrink=sh),g(.1,.003,.006))
b=lambda x,c,w:SubQDA(x,c,w,5,.3)
for al in (.25,.75): go(f"sq5 sh.3 al{al}| k.1",ALL,lambda x,c,w:SubQDA(x,c,w,5,.3,al),g(.1,.003,.006))
for k,a,bb in ((.05,.003,.006),(.03,.003,.006),(.05,.001,.002),(.1,.001,.002),(.1,.01,.02)): go(f"sq5 sh.3| k{k} {a}/{bb}",ALL,b,g(k,a,bb))
for lo,hi in ((-4,4),(-3,5),(-2,6),(-5,3)): go(f"sq5 sh.3| k.1 clamp {lo},{hi}",ALL,b,g(.1,.003,.006,lo=lo,hi=hi))
for ks,off in ((.7,0),(1.2,0),(1.2,.5),(1,.5)): go(f"sq5 sh.3| k.1 act*{ks}+{off}",ALL,b,g(.1,.003,.006,ks=ks,off=off))
for nm,cols in (("no rpatch",G1+feats.WH+I+ST),("no stats-slow",[c for c in ALL if c not in ST or c[1]!="s" and c[:2]!="ms"]),("no glide/held",[c for c in ALL if c not in("glide","held")]),("no phase cues",[c for c in ALL if c not in NEW]),("no inst",BASE+ST),("no whisper",[c for c in ALL if c not in feats.WH]),("no ms",[c for c in ALL if not c.startswith("ms")]),("no dyn",[c for c in ALL if not c.startswith("dyn") and c!="duty"])): go(f"{nm}| k.1",cols,b,g(.1,.003,.006))
print("\nby matched miss:"); [print(f"{e:.4f} fa5 {f:.4f}@{mi:.3f} auc {a:.4f} {n}") for e,f,mi,a,n in sorted(res)]
