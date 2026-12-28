from pathlib import Path
import csv,subprocess,math,statistics,time,sys,os
root=Path(__file__).resolve().parents[2]
exe=root/"engine/target/release/examples"/("mcts_compare.exe" if os.name=="nt" else "mcts_compare")
model=root/"models/zero-roll-s101-V74.bin"
out=root/"engine/target/mcts-pilot"
first=int(sys.argv[1]) if len(sys.argv)>1 else 9001000
n=int(sys.argv[2]) if len(sys.argv)>2 else 128
workers=int(sys.argv[3]) if len(sys.argv)>3 else 1
batch=32
modes=[("zero","zero","50000nodes"),("E50k","expectimax","50000nodes"),("M50k","mcts","50000nodes"),("E5ms","expectimax","5ms"),("M5ms","mcts","5ms")]
allrows={label:[] for label,_,_ in modes}; wall={label:0. for label,_,_ in modes}
run=out/f"data-{first}-{n}-{workers}"
run.mkdir(parents=True,exist_ok=False)
def summary():
 base={int(r["seed"]):int(r["score"]) for r in allrows["zero"]}
 for label,_,_ in modes:
  a=allrows[label]; k=len(a)
  if not k:continue
  sc=[int(r["score"]) for r in a]; d=[int(r["score"])-base[int(r["seed"])] for r in a if int(r["seed"]) in base]
  dec=sum(int(r["decisions"]) for r in a)
  def avg(key):return sum(int(r[key]) for r in a)/dec
  print(f"{label} n={k} avg={statistics.mean(sc):.3f} vs0={statistics.mean(d):+.3f} +/-{1.96*statistics.stdev(d)/math.sqrt(len(d)):.3f} ms/step={avg('ns')/1e6:.3f} nodes/step={avg('nodes'):.1f} evals/step={avg('evals'):.1f} throws/step={avg('throws'):.1f} games/s={k/wall[label]:.2f}",flush=True)
 for l,r in [("M50k","E50k"),("M5ms","E5ms")]:
  rb={int(x["seed"]):int(x["score"]) for x in allrows[r]}
  d=[int(x["score"])-rb[int(x["seed"])] for x in allrows[l] if int(x["seed"]) in rb]
  if len(d)>1:print(f"{l}-{r}: n={len(d)} delta={statistics.mean(d):+.3f} +/-{1.96*statistics.stdev(d)/math.sqrt(len(d)):.3f}",flush=True)
for offset in range(0,n,batch):
 size=min(batch,n-offset)
 order=[modes[0]]+(modes[1:] if offset//batch%2==0 else list(reversed(modes[1:])))
 for label,mode,budget in order:
  t=time.perf_counter();p=subprocess.run([str(exe),str(model),str(first+offset),str(size),str(workers),mode,budget,"1","15"],cwd=root,capture_output=True,text=True,check=True)
  wall[label]+=time.perf_counter()-t
  data=list(csv.DictReader(p.stdout.splitlines()))
  assert len(data)==size and {int(r["seed"]) for r in data}==set(range(first+offset,first+offset+size))
  allrows[label].extend(data)
  (run/f"{label}-{offset}.csv").write_text(p.stdout)
  (run/f"{label}-{offset}.log").write_text(p.stderr)
  print(label,offset,p.stderr.strip(),flush=True)
 summary()
print("RESULTS",run,flush=True)
