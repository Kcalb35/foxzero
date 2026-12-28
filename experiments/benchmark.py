from pathlib import Path
import csv,hashlib,statistics as st,subprocess as sp,time,sys,os
ROOT=Path(__file__).resolve().parents[1]
EXE=ROOT/"engine/target/release/examples"/("expectimax.exe" if os.name=="nt" else "expectimax")
LEARN=EXE.with_name("learn.exe" if os.name=="nt" else "learn")
MODEL=ROOT/"models/zero-roll-s101-V74.bin"
first=int(sys.argv[1]) if len(sys.argv)>1 else 9002000
out=ROOT/"engine/target"/("benchmark-"+time.strftime("%Y%m%d-%H%M%S"))
out.mkdir(parents=True,exist_ok=False)
def run(cmd):
 start=time.perf_counter()
 p=sp.run([str(x) for x in cmd],cwd=ROOT,capture_output=True,text=True,check=True)
 return p,time.perf_counter()-start
def bench(prec,mode,n,threads):
 label=f"{prec}-{mode}-{threads}t"
 cmd=[EXE,MODEL,first,n,threads,mode,first+72000000]+(["--int16"] if prec=="int16" else [])
 p,wall=run(cmd);rows=list(csv.DictReader(p.stdout.splitlines()))
 assert len(rows)==n and sorted(int(r["seed"]) for r in rows)==list(range(first,first+n))
 (out/f"{label}.csv").write_text(p.stdout,encoding="utf-8");(out/f"{label}.log").write_text(p.stderr,encoding="utf-8")
 dec=sum(int(r["decisions"]) for r in rows)
 result=dict(precision=prec,mode=mode,threads=threads,games=n,decisions=dec,us_per_decision=sum(int(r["ns"]) for r in rows)/dec/1000,games_s=n/wall,wall_s=wall,mean_score=st.mean(int(r["score"]) for r in rows),nodes_per_decision=sum(int(r["nodes"]) for r in rows)/dec,eval_requests_per_decision=sum(int(r["eval"]) for r in rows)/dec)
 print(label,result,flush=True);return result
def main():
 print("V74 SHA256",hashlib.sha256(MODEL.read_bytes()).hexdigest(),flush=True)
 results=[]
 for cfg in [("int16","zero",1500,1),("fp32","zero",1500,1),("int16","10000nodes",128,1),("int16","50000nodes",128,1),("int16","50000nodes",128,8),("fp32","50000nodes",64,1),("int16","5ms",128,1)]:
  results.append(bench(*cfg))
 with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
 p,wall=run([LEARN,MODEL,out/"selfplay",2200000000,128,50,8,"train-deviate",40,"--one-roll",50000,3200000000,"--int16"])
 print("selfplay games/s",128/wall,p.stderr,flush=True)
 (out/"selfplay.log").write_text(p.stdout+"\n"+p.stderr+f"\nwall_s={wall:.6f}\ngames_s={128/wall:.6f}\n",encoding="utf-8")
 print("BENCHMARK",out,flush=True)
if __name__=="__main__":main()
