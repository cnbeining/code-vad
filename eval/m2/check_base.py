from m2eval import *
dev=cu.Dev(); B=Bench(dev); names=cu.cue_names(); C={c:cu.dump(w,len(names)) for c,w in dev.waves.items()}
B.nested(lambda t:None,lambda _,ids:[C[c][3] for c in ids],name="row 26 (C probabilities)")
