from lab3 import *
if __name__=="__main__":
    L=Lab(); D=L.D; E=ext_sets(D,L.nk,S6)
    for al in (.3,.5): M=Model(L.nk,*E,nd=8,shrink=.05,alpha=al); short(L,f"al{al} on .06",tempo3(M),.8,.06,verbose=True)
    M=Model(L.nk,*E,nd=8,shrink=.05,alpha=.3)
    for w_,a_,b_,on in ((.07,.003,.006,.06),(.07,.004,.006,.06),(.05,.004,.006,.065),(.1,.004,.006,.06),(.1,.004,.006,.055)): short(L,f"worth {w_} {a_}/{b_} on {on}",tempo3(M,worth=w_,start=a_,stop=b_),.8,on,verbose=True)
