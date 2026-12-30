"""How rival VADs, and this detector, hear the synthetic voice of tests/test_regressions.c at a commit.
    .venv/bin/python eval/m2/stimulus.py [REF ...]         # default: e26a948 (the old voice) HEAD (the new one)
The voice is made by that commit's own make_sources() and mix(); only its main() is replaced. Controls: real voices and noise."""
import os
os.environ["ORT_DISABLE_TELEMETRY"]="1"   # before onnxruntime is imported
import json, subprocess, sys, tempfile
from fit import *
CASES={"A84_start":(0,300),"A84_after2s":(200,500),"A36_start":(0,300),"A36_after2s":(200,500),"B_zeros":(50,250),"C_clean":(200,500),"long_clean":(200,3200),"long_10dB":(200,3200)}  # speech, in frames
NETS=("silero_v5","silero_v6","ten_10ms","ten_16ms")
MAIN="""static void put(const char *name, int frames) { FILE *f = fopen(name, "wb"); fwrite(pcm, 2, (size_t)frames * FR, f); fclose(f); }
int main(void)
{
    make_sources();
    mix(SEC(3), 0, SEC(3), rms(-26.0), rms(-84.0)); put("A84_start.raw", SEC(3));
    mix(SEC(5), SEC(2), SEC(5), rms(-26.0), rms(-84.0)); put("A84_after2s.raw", SEC(5));
    mix(SEC(3), 0, SEC(3), rms(-26.0), rms(-36.0)); put("A36_start.raw", SEC(3));
    mix(SEC(5), SEC(2), SEC(5), rms(-26.0), rms(-36.0)); put("A36_after2s.raw", SEC(5));
    mix(SEC(2.5), SEC(0.5), SEC(2.5), rms(-26.0), 0.0); put("B_zeros.raw", SEC(2.5));
    mix(SEC(5), SEC(2), SEC(5), rms(-23.27), 0.0); put("C_clean.raw", SEC(5));
    mix(SEC(32), SEC(2), SEC(32), rms(-26.0), 0.0); put("long_clean.raw", SEC(32));
    mix(SEC(32), SEC(2), SEC(32), rms(-26.0), rms(-36.0)); put("long_10dB.raw", SEC(32));
    return 0;
}
"""
def make(ref,out):
    tar=subprocess.run(["git","-C",str(m.ROOT),"archive",ref,"tests","src","include"],capture_output=True,check=True).stdout; subprocess.run(["tar","-x","-C",str(out)],input=tar,check=True)
    s=(out/"tests/test_regressions.c").read_text(); (out/"gen.c").write_text(s[:s.index("int main(void)")]+MAIN)
    subprocess.run(["cc","-std=c99","-O1","-w","-Iinclude","-Isrc","-Itests","gen.c",*map(str,sorted(out.glob("src/l*/*.c"))),"-o","gen","-lm"],cwd=out,check=True); subprocess.run([out/"gen"],cwd=out,check=True)
def tau5(dev):
    """each system's threshold at 5 % miss on the whole dev headline pool, as eval_vad.py fits it"""
    y=np.concatenate([dev.labels[r["clip_id"]][0] for r in dev.records]); out={}
    for n in NETS:
        d=ev.dets.REGISTRY[n][1](); out[n]=ev.tau_at_miss(np.concatenate([ev.score_clip(d,dev.waves[r["clip_id"]])[0] for r in dev.records]),y,5,False)
    return out
if __name__=="__main__":
    dev=cu.Dev(); tau=tau5(dev); print("tau5 on dev:",{k:round(float(v),4) for k,v in tau.items()}); rows=[]
    tmp=tempfile.TemporaryDirectory(); ev.require_fresh_build(); ours=cv.Library(m.ROOT/"build/libcode_vad.so")
    for ref in sys.argv[1:] or ["e26a948","HEAD"]:
        d=m.Path(tmp.name)/ref; d.mkdir(); make(ref,d)
        for c,(a,b) in CASES.items(): rows.append((f"{ref} {c}",[(np.fromfile(d/f"{c}.raw","<i2"),slice(a,b))]))
    recs=manifest(); real=[r for r in recs if r["class_label"]=="speech_clean" and r["subcategory"]=="anechoic"][:20]; W=[]
    for r in real:
        x=wav(r); W.append((x,ev.overlap_us([(p*1000,q*1000) for p,q in r["speech_segments_ms"]],len(x)//160)>=5000))
    rows.append(("CONTROL 20 real clean voices",W)); rows.append(("CONTROL white noise -26 dBFS",[(np.clip(np.random.default_rng(0).standard_normal(80000)*32768*10**(-26/20),-32767,32767).astype(np.int16),slice(0,500))]))
    print(f"{'signal':34s}"+"".join(f"| {n:9s} med  >=.5 >=tau5 " for n in NETS)+"| this detector decides")
    for name,clips in rows:
        line=f"{name:34s}"
        for n in NETS:
            det=ev.dets.REGISTRY[n][1](); s=np.concatenate([ev.score_clip(det,x)[0][k] for x,k in clips]); line+=f"|       {np.median(s):7.3f} {(s>=.5).mean():5.2f} {(s>=tau[n]).mean():5.2f}  "
        print(line+"|  %.2f"%np.concatenate([ev.score_clip(ours,x)[1][k] for x,k in clips]).mean(),flush=True)
