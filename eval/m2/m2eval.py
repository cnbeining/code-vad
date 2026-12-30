"""Leak-free outer-fold evaluation (protocol of 4315b3c:eval/fit_scorer.py::as_system).
Fold k's model is fitted on the other four folds, scored on those four folds, and
its tau1/tau5 come from those scores only. Nothing is fitted on stitched scores."""
import sys
import m2lib as m, numpy as np
cu, cv, ev = m.cu, m.cv, m.ev

def logistic(z): return 1/(1+np.exp(-np.clip(z,-60,60)))

class Bench:
    def __init__(self, dev):
        self.dev=dev; self.rec=dev.records; self.bab=dev.babble
        self.labels=[dev.labels[r["clip_id"]] for r in self.rec]
        self.kind=[m.kind(r) for r in self.rec]
        self.fold=dev.fold; self.group=dev.group
        self.blind=[]
        for r in self.bab:
            keys=set(cv.keys_of(r))
            self.blind.append([k for k in range(cv.K) if not keys & {x for i,q in enumerate(self.rec) if dev.fold[i]!=k for x in cv.keys_of(q)}])

    def nested(self, fit, score, quiet=False, name=""):
        """fit(train_idx)->model; score(model, clip_ids)->[prob per clip]"""
        n=len(self.rec); ids=[r["clip_id"] for r in self.rec]
        out={"name":name,"role":"candidate","scores":[None]*n,"tau5":[],"tau1":[]}
        babs=[[] for _ in self.bab]; models=[]
        for k in range(cv.K):
            train=[i for i in range(n) if self.fold[i]!=k]
            mod=fit(train); models.append(mod); s=score(mod,ids)
            for i in range(n):
                if self.fold[i]==k: out["scores"][i]=s[i]
            for p in (5,1):
                out[f"tau{p}"].append(ev.tau_at_miss(cv.joined(s,self.labels,train),cv.joined(None,self.labels,train,0),p,False))
            need=[j for j in range(len(self.bab)) if k in self.blind[j]]
            if need:
                for j,x in zip(need,score(mod,[self.bab[j]["clip_id"] for j in need])): babs[j].append(x)
        for p in (5,1): out[f"hit{p}"]=[s>=out[f"tau{p}"][self.fold[i]] for i,s in enumerate(out["scores"])]
        r=self.metrics(out); r["models"]=models; r["sys"]=out
        for snr in (None,10,5,0):
            js=[j for j in range(len(self.bab)) if babs[j] and (snr is None or self.bab[j]["snr_db"]==snr)]
            if js:
                s=np.concatenate([np.mean(babs[j],0) for j in js]); y=np.concatenate([self.dev.labels[self.bab[j]["clip_id"]][0] for j in js])
                r["bab" if snr is None else f"bab{snr}"]=ev.roc_auc(s,y)
        r["nbab"]=sum(bool(b) for b in babs)
        if not quiet: print(self.line(name,r),flush=True)
        return r

    def metrics(self,out):
        n=len(self.rec); r=cv.pooled_metrics(out,self.labels,range(n))
        for g in ("singing","instrumental","nonspeech","real_world","clean_speech","steady_noise"):
            idx=[i for i in range(n) if self.kind[i]==g]; q=cv.pooled_metrics(out,self.labels,idx) if g not in("singing","instrumental","nonspeech") else None
            y=cv.joined(None,self.labels,idx,0); h=cv.joined(out["hit5"],self.labels,idx)
            r[g]=(float(h[~y].mean()) if (~y).any() else None, float((~h[y]).mean()) if y.any() else None)
        sc=cv.joined(out["scores"],self.labels,range(n)); yy=cv.joined(None,self.labels,range(n),0)
        # DIAGNOSTIC, not a protocol figure: FA of the pooled held-out scores at exactly 5 % / 1 % pooled miss
        r["eq5"],r["eq1"]=(float((sc[~yy]>=ev.tau_at_miss(sc,yy,p,False)).mean()) for p in (5,1))
        lag=cv.lags(self.rec,self.labels,out["hit5"]); r["on"]=lag["onset"]["median_ms"]; r["off"]=lag["offset"]["median_ms"]
        r["byfold"]=[cv.pooled_metrics(out,self.labels,[i for i in range(n) if self.fold[i]==k])["fa5"] for k in range(cv.K)]
        return r

    @staticmethod
    def line(name,r):
        return (f"{name:34s} FA5 {r['fa5']:.4f}@{r['miss5']:.3f} FA1 {r['fa1']:.4f}@{r['miss1']:.4f} AUC {r['auc']:.4f} [matched {r['eq5']:.4f}/{r['eq1']:.3f}] | FA5 sing {r['singing'][0]:.3f} inst {r['instrumental'][0]:.3f} nons {r['nonspeech'][0]:.3f} stdy {r['steady_noise'][0]:.3f} real {r['real_world'][0]:.3f} cln {r['clean_speech'][0]:.3f} | miss real {r['real_world'][1]:.3f} stdy {r['steady_noise'][1]:.3f} cln {r['clean_speech'][1]:.3f} | bab {r.get('bab',0):.3f} ({r.get('bab10',0):.2f}/{r.get('bab5',0):.2f}/{r.get('bab0',0):.2f}) | lag {r['on']:.0f}/{r['off']:.0f} | folds "+" ".join(f"{x:.3f}" for x in r["byfold"]))

    def weights(self, train, boost=3.0):
        """category share of frames kept, groups equal within a category, capped at 3x"""
        fr={i:len(self.labels[i][0]) for i in train}; tot=sum(fr.values()); cells={}; gs={}
        for i in train:
            c=(self.kind[i],self.group[i]); cells[c]=cells.get(c,0)+fr[i]; gs.setdefault(self.kind[i],set()).add(self.group[i])
        sh={c:sum(v for (cc,_),v in cells.items() if cc==c)/tot for c in gs}
        w={i:min(sh[self.kind[i]]/len(gs[self.kind[i]])/cells[self.kind[i],self.group[i]],boost/tot) for i in train}
        s=sum(w[i]*fr[i] for i in train); return {i:w[i]/s for i in train}
