"""Fat-trim on external cross-validation only: leave one cue out, then remove in that order while nothing is lost. dev is not read.
    .venv/bin/python eval/m2/loo.py [jobs]"""
from extval import *; import multiprocessing as mp
KIND=["evidence","glide","misfit","misfit_in","fit","speed_ctx","fast_c1","fast_c2","fast_c3","fast_c4","fast_c7","mean_voicing","mean_flux","dev_c2","dev_c3","dev_c4","dev_c6","dev_c7","dev_centroid","dev_flux","depth","depth_spread","duty","snr","snr_high","speed","voicing"]
ACT=["snr_low","snr_middle","evidence","top60","mean120","drop","voicing","rise"]
def cost(r): return r["eq5"]+.02*r["fa1"]+.5*(1-r["auc"])
def task(drop):
    kd={d for d in drop if d<G[1]}; ad={d-G[1] for d in drop if d>=G[1]}; r=G[0].run(lambda D:SubModel(D,G[1],G[2],kd=kd,ad=ad)); return drop,cost(r),r
if __name__=="__main__":
    jobs=int(sys.argv[1]) if len(sys.argv)>1 else 3; nc,nk=sizes(); V=ExtVal(nc,nk,share=.4); G=(V,nk,nc); name=lambda i:KIND[i] if i<nk else "active:"+ACT[i-nk]; assert nk==len(KIND) and nc-nk==len(ACT)
    with mp.get_context("fork").Pool(jobs) as pool:
        base=task(()); print(ExtVal.line("all cues",base[2]),"\nleave one out: change of cost, x1000 (positive: the cue helps)",flush=True); loo=sorted(pool.imap_unordered(task,[(i,) for i in range(nc)]),key=lambda t:t[1])
        for d,c,r in loo: print(f"  {name(d[0]):24s} {1000*(c-base[1]):+6.2f}   FA5 {r['eq5']:.4f} AUC {r['auc']:.4f}",flush=True)
        order=[d[0] for d,_,_ in loo]; steps=[tuple(order[:n]) for n in range(2,15,2)]
        print("cumulative removal, in that order")
        for d,c,r in pool.imap(task,steps): print(f"  -{len(d):2d} {1000*(c-base[1]):+6.2f} FA5 {r['eq5']:.4f} FA1 {r['fa1']:.3f} AUC {r['auc']:.4f} rel {r['rel']:.0f} | last out: {', '.join(name(i) for i in d[-2:])}",flush=True)
        print("order",order)
