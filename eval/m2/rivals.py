from two import *; from concurrent.futures import ProcessPoolExecutor
def one(a): n,w=a; return ev.score_clip(ev.dets.REGISTRY[n][1](),w)[0]
if __name__=="__main__":
    dev=cu.Dev(); B=Bench(dev); C={}
    for n in ("silero_v5","silero_v6","ten_10ms"):
        ks=list(dev.waves)
        with ProcessPoolExecutor(2) as ex: C[n]=dict(zip(ks,ex.map(one,[(n,dev.waves[k]) for k in ks])))
        r=B.nested(lambda t:None,lambda _,ids:[C[n][c] for c in ids],name=n); o=r["sys"]
        top=sorted(range(len(B.rec)),key=lambda i:-(o["hit5"][i]&~B.labels[i][0]).sum())[:7]; print("     worst:",", ".join(f"{B.rec[i]['clip_id'][4:]} {(o['hit5'][i]&~B.labels[i][0]).sum()}" for i in top))
    pickle.dump(C,open(m.ROOT/"build/rivals.pkl","wb"))
