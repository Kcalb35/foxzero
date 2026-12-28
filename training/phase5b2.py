"""Phase 5B.2 paired screening and self-play benchmark."""
import argparse
import csv
import json
import subprocess
from pathlib import Path
from time import perf_counter
import numpy as np

EXE = Path("engine/target/release/examples")
OUT = Path("runs/phase5b2-bench")
V74 = "models/zero-roll-s101-V74.bin"
V68 = "desktop/src-tauri/b3align-s101-V68.bin"
THREADS = 10
BUDGETS = [10000, 20000, 50000, 100000, 200000]


def play(name, model, mode, offset, n):
    path = OUT / (name+".csv")
    args = [str(EXE/"expectimax"), str(model), str(9000000+offset), str(n),
            str(THREADS), mode, str(81000000+offset)]
    if not path.exists():
        start = perf_counter()
        data = subprocess.check_output(args, text=True)
        elapsed = perf_counter()-start
        meta = dict(command=args, elapsed=elapsed)
        path.with_suffix(".json").write_text(json.dumps(meta))
        path.write_text(data, encoding="ascii")
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["command"] == args
    with path.open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r:int(r["seed"]))
    assert [int(r["seed"]) for r in rows] == list(range(9000000+offset,9000000+offset+n))
    return {k:np.array([float(r[k]) for r in rows]) for k in rows[0] if k!="choices"}


def bench(nodes):
    prefix = OUT / f"train-{nodes}"
    args = [str(EXE/"learn"), V74, str(prefix), "2200000000", "64", "50",
            str(THREADS), "train-deviate", "40", "--one-roll", str(nodes), "3200000000"]
    path = prefix.with_suffix(".json")
    if not path.exists():
        meta = json.loads(subprocess.check_output(args))
        meta["command"] = args
        path.write_text(json.dumps(meta))
    meta = json.loads(path.read_text())
    assert meta["command"] == args and meta["one_roll"] == [nodes,3200000000]
    return meta["games"]/meta["seconds"]


def interval(x):
    h = 1.96*x.std(ddof=1)/np.sqrt(len(x))
    return [x.mean(),x.mean()-h,x.mean()+h]


def screen():
    OUT.mkdir(exist_ok=True)
    zero=play("zero",V74,"zero",1200,512)["score"]
    for name,model,mode in [("greedy",V68,"greedy"),("zero",V74,"zero")]+[
            (str(b),V74,f"{b}nodes") for b in BUDGETS]:
        speed = bench(int(name)) if name.isdigit() else 0
        print(name,"games/s",speed,flush=True)
        r=play(name,model,mode,1200,512)
        x=r["score"]
        print(name,x.mean(),interval(x-zero),r["ns"].sum()/r["decisions"].sum()/1e6,flush=True)


RUN = Path("runs/phase5b2")
DOC = Path("docs/data/phase5b")
CONFIRM = (1712,1536)
COMPARE = (3248,1536)


def stats(name, r, reference, baseline):
    x = r["score"]
    diff = x-reference["score"]
    mean,lo,hi = interval(diff)
    total = r["decisions"].sum()
    return dict(policy=name, games=len(x), mean=x.mean(), sd=x.std(ddof=1),
                minimum=int(x.min()), maximum=int(x.max()), p05=np.percentile(x,5),
                median=np.median(x), gt280=(x>280).mean(), ge300=(x>=300).mean(),
                lt250=(x<250).mean(), reference=baseline, reference_mean=reference["score"].mean(),
                delta=mean, low=lo, high=hi, worst_delta=int(diff.min()),
                min_score_gap=int(x.min()-reference["score"].min()), win=(diff>0).mean(),
                ms=r["ns"].sum()/total/1e6, nodes=r["nodes"].sum()/total,
                fallback=r["fallback"].sum()/total, throws=r["throws"].sum()/total)


def write(name,rows):
    with (DOC/f"phase5b2-{name}.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_block(prefix, offset, n, configs):
    results={}
    for name,model,mode in configs:
        results[name]=play(prefix+name,model,mode,offset,n)
    write(prefix+"scores",[dict(seed=9000000+offset+i,
                  **{label:int(r["score"][i]) for label,r in results.items()}) for i in range(n)])
    return results


def summarize(results, baseline):
    return [stats(name,r,results[baseline],baseline) for name,r in results.items()]


def show(rows):
    for row in rows:
        print(row["policy"]," ".join(f"{row[k]:.3f}" for k in
              ("mean","sd","minimum","gt280","delta","low","high","ms")),flush=True)


BASE=[("greedy",V68,"greedy"),("zero",V74,"zero")]


def budgets(nodes):
    return [(str(b),V74,f"{b}nodes") for b in nodes]


def benchmark():
    screen()
    results=compare_block("",1200,512,BASE+budgets(BUDGETS))
    table=summarize(results,"zero")
    for row in table:
        k=row["policy"]
        speed=bench(int(k)) if k.isdigit() else 0
        row.update(games_s=speed, gain_per_second=row["delta"]*speed,
                   hours_60k=60000/speed/3600 if speed else "",
                   days_75gen=4050000/speed/86400 if speed else "")
    write("budgets",table)
    show(table)


def confirm(nodes):
    results=compare_block("confirm-",*CONFIRM,BASE+budgets(nodes))
    table=summarize(results,"zero")
    show(table)
    for row in table:
        k=row["policy"]
        speed=bench(int(k)) if k.isdigit() else 0
        row.update(games_s=speed, gain_per_second=row["delta"]*speed,
                   lower_per_second=row["low"]*speed)
    write("confirm",table)


def evaluate(nodes,ms):
    policies=[(f"V{v}",V74 if v==74 else RUN/f"V{v}.bin",f"{nodes}nodes") for v in range(74,78)]
    results=compare_block("final-",*COMPARE,BASE+policies)
    table=summarize(results,"zero")
    for name in ["V74","V75","V76","V77"]:
        for ref in ["greedy","V74"]:
            table.append(stats(name,results[name],results[ref],ref))
    write("final",table)
    show(table)
    timed=compare_block("time-",COMPARE[0],512,BASE+[
        (name,model,f"{ms}ms") for name,model,_ in (policies[0],policies[-1])])
    rows=summarize(timed,"zero")
    rows.append(stats("V77",timed["V77"],timed["V74"],"V74"))
    write("time",rows)
    show(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["screen","confirm","eval"])
    parser.add_argument("--nodes",type=int,nargs="+",choices=BUDGETS)
    parser.add_argument("--ms",type=int)
    args=parser.parse_args()
    if args.stage=="screen":
        benchmark()
    elif args.stage=="confirm":
        confirm(args.nodes or BUDGETS[:3])
    else:
        if not args.nodes or len(args.nodes)!=1 or not args.ms:
            parser.error("eval needs one --nodes value and --ms")
        evaluate(args.nodes[0],args.ms)
