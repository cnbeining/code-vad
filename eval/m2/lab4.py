from lab3 import *
if __name__=="__main__":
    L=Lab(); D=L.D; E=ext_sets(D,L.nk,S6); M=Model(L.nk,*E,nd=8,shrink=.05,alpha=.3)
    short(L,"q^2 base",tempo3(M),verbose=True)
    for r_ in (.8,1.): short(L,f"q^2 hyst ratio {r_}",tempo3(M),r_)
    for on in (.055,.07,.09): short(L,f"q^2 on {on} ratio .8",tempo3(M),.8,on,verbose=on==.07)
    for w_,a_,b_ in ((.15,.003,.006),(.1,.002,.006),(.07,.003,.006),(.1,.004,.006)): short(L,f"q^2 worth {w_} {a_}/{b_} on .06",tempo3(M,worth=w_,start=a_,stop=b_),.8,.06)
