from lab1 import *
L=Lab(); print("ext",len(L.D["y"]),"frames",L.D["digest"][:12])
def mod(share,nd=8,sh=.05,al=.3): return Model(L.nk,*ext_sets(L.D,L.nk,share),nd=nd,shrink=sh,alpha=al)
if __name__=="__main__":
    for n,sh in (("no flat",S5),("flat .03",dict(S5,flat=.03)),("flat .08",dict(S5,flat=.08))):
        M=mod(sh); L.trial(n,tempo(M))
    L.trial("flat .08 worth .05",tempo(M,worth=.05)); L.trial("flat .08 act*1.3-.5",tempo(M,aks=1.3,aoff=-.5)); L.trial("flat .08 act-1 worth.05",tempo(M,aoff=-1,worth=.05))
