from lab9 import *
L=Lab(); D=L.D; orig=L.probes; ft.COLD=.25
def H(h): L.probes=lambda pr_,on,off,_=3:orig(pr_,on,off,h)
E8=ext_sets(D,L.nk,S7); M=Keep(KEEP,E8,nd=8,alpha=.3,shrink=.05)
E9=ext_sets(D,L.nk,dict(S7,hum=.06)); Mh=Keep(KEEP,E9,nd=8,alpha=.3,shrink=.05)
for n,mm,h,fr_,w_,a_,rel,rat,on in (("",M,0,3,.06,.0035,.8,.9,.06),("",M,0,3,.06,.0035,.95,1.,.06),("",M,0,3,.06,.0035,.95,1.,.07),("hum .06",Mh,0,3,.06,.0035,.95,1.,.06),("hum .06",Mh,0,4,.05,.0035,.95,1.,.065)):
    H(h); short(L,f"{n} hang{h} fresh {fr_} w {w_} {a_} rel {rel} on {on} r{rat}",tempo7(mm,fresh=fr_,worth=w_,start=a_,rel=rel),rat,on,verbose=True)
