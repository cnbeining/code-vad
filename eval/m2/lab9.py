from lab8 import *
DROP=['plateau/run/flat','persist','variation','mean slow cep','coherence','bright','moves','sd fast','flux','held']
KEEP=[i for i in range(65) if not any(i in G[g] for g in DROP)]
if __name__=="__main__":
    L=Lab(); D=L.D; orig=L.probes; L.probes=lambda pr_,on,off,_=3:orig(pr_,on,off,1)
    def mk(cold): ft.COLD=cold; return Keep(KEEP,ext_sets(D,L.nk,S7),nd=8,alpha=.3,shrink=.05)
    M=mk(.25)
    for fr_,w_,a_,b_,on in ((4,.07,.003,.006,.06),(2,.07,.003,.006,.06),(4,.05,.003,.006,.06),(2,.1,.003,.006,.055),(4,.07,.004,.006,.06),(4,.07,.003,.006,.05),(1,.07,.003,.006,.06),(4,.1,.004,.006,.05)):
        short(L,f"fresh {fr_} w {w_} {a_}/{b_} on {on}",tempo7(M,fresh=fr_,worth=w_,start=a_,stop=b_),.8,on,verbose=True)
