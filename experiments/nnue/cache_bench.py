"""Single-thread matched V74 search benchmark, isolated from the live engine."""
import csv
import os
from pathlib import Path
import shutil
import statistics
import subprocess
from prepare import prepare

here=Path(__file__).resolve().parent
root=here.parents[1]
lab=root/'engine/target/nnue-cache'
lab.mkdir(parents=True,exist_ok=True)
prepare(root,lab)
shutil.copy(here/'roll_cache.rs',lab/'src/roll_cache.rs')

def patch(name,old,new):
    p=lab/name
    s=p.read_text()
    assert s.count(old)==1,old
    p.write_text(s.replace(old,new))

patch('src/search.rs','mod one_roll;', 'mod one_roll;\n#[path="roll_cache.rs"] pub mod roll_cache;')
patch('src/search.rs','self.estimate(&s)?','roll_cache::lookup(&s,||self.estimate(&s))?')
patch('src/one_roll.rs','self.leaf.estimate(&child)?','roll_cache::lookup(&child,||self.leaf.estimate(&child))?')
ex='examples/expectimax.rs'
patch(ex,'let mut s = Solo.initial();','foxzero::search::roll_cache::begin(std::env::var("SLOTS").unwrap().parse().unwrap()); let mut s = Solo.initial();')
patch(ex,'interrupted,choices','interrupted,choices,cache_hits')
patch(ex,'{choices}",','{choices},{}",')
patch(ex,'times.iter().max().unwrap()','times.iter().max().unwrap(), foxzero::search::roll_cache::hits()')
subprocess.run(['cargo','build','--offline','--release','--example','expectimax'],cwd=lab,check=True)
exe=lab/'target/release/examples/expectimax.exe'
for mode,n in [('10000nodes',6),('50000nodes',2),('10ms',2)]:
    rows={v:[] for v in ['fp','int','fp-cache','int-cache']}
    for i in range(4):
        for v in list(rows)[i:]+list(rows)[:i]:
            env=dict(os.environ,SLOTS='32768' if v.endswith('cache') else '0')
            env.pop('FOX_BITS',None)
            if v.startswith('int'):
                env['FOX_BITS']='16'
            raw=subprocess.check_output([exe,root/'models/zero-roll-s101-V74.bin',str(9000000+n*i),str(n),'1',mode,str(81000000+n*i)],env=env,stderr=subprocess.DEVNULL,text=True)
            rows[v].extend(csv.DictReader(raw.splitlines()))
    for v,z in rows.items():
        with (lab/f'{mode}-{v}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=z[0])
            w.writeheader()
            w.writerows(z)
        assert len(z)==4*n
        ref=rows[v.split('-')[0]]
        if mode.endswith('nodes'):
            for a,b in zip(z,ref):
                assert all(a[k]==b[k] for k in a if k not in ('ns','max_ns','cache_hits'))
        def total(k):return sum(int(x[k]) for x in z)
        d=[int(x['score'])-int(y['score']) for x,y in zip(z,ref)]
        print(mode,v,len(z),total('decisions'),*[round(total(k)/total('decisions'),3) for k in ('ns','nodes','eval','cache_hits','throws','fallback')],round(total('cache_hits')/total('eval'),4),round(total('score')/len(z),3),round(statistics.mean(d),3),round(1.96*statistics.stdev(d)/len(d)**.5,3),flush=True)
