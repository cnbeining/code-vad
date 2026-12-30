from lab3 import *; import fit as ft
if __name__=="__main__":
    L=Lab(); D=L.D; S7=dict(S6,hum=.02); print("cold clips",D["cold"].sum())
    for cold in (0.001,.1,.25):
        ft.COLD=cold; M=Model(L.nk,*ext_sets(D,L.nk,S7),nd=8,shrink=.05,alpha=.3); short(L,f"cold {cold} hum on .06",tempo3(M),.8,.06,verbose=True)
    for w_,a_,b_,on in ((.07,.003,.006,.06),(.07,.004,.006,.06)): short(L,f"cold .25 worth {w_} {a_}/{b_} on {on}",tempo3(M,worth=w_,start=a_,stop=b_),.8,on,verbose=True)
    ft.COLD=.4; M=Model(L.nk,*ext_sets(D,L.nk,S7),nd=8,shrink=.05,alpha=.3); short(L,f"cold .4 on .06",tempo3(M),.8,.06,verbose=True)
