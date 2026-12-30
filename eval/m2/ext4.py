from ext3lib import *
def ev_(drop_,**k): go("-"+",".join(drop_),drop_,al=.3,**k); return res[-1][0]
cur=[]; best=ev_([]); 
while True:
    c=[(ev_(cur+[g]),g) for g in G if g not in cur]; v,g=min(c)
    if v>best+.0015 or len(cur)>=11: break
    cur.append(g); best=min(best,v); print(f"== dropped {g}: {v:.4f}",flush=True)
print("final drop",cur)
for nd in (5,6,7,8): 
    for al in (.2,.3,.5):
        for sh in (.02,.05,.15): go(f"FINAL nd{nd} al{al} sh{sh}",cur,nd,sh,al)
