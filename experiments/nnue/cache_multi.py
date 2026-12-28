# Eight workers, four rotations of 16 games. Use engine wall time including game initialization.
import csv,os,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[2]
lab=root/'engine/target/nnue-cache'
exe=lab/'target/release/examples/expectimax.exe'
names=['fp','int','fp-cache','int-cache']
rows={v:[] for v in names}
for i in range(4):
    for v in names[i:]+names[:i]:
        env=dict(os.environ,SLOTS='32768' if v.endswith('cache') else '0')
        env.pop('FOX_BITS',None)
        if v.startswith('int'):
            env['FOX_BITS']='16'
        result=subprocess.run([exe,root/'models/zero-roll-s101-V74.bin',str(9001712+16*i),'16','8','50000nodes',str(81001712+16*i)],env=env,capture_output=True,text=True,check=True)
        elapsed=float(result.stderr.split()[-1].rstrip('s'))
        batch=sorted(csv.DictReader(result.stdout.splitlines()),key=lambda x:int(x['seed']))
        assert len(batch)==16
        for x in batch:x['batch_seconds']=elapsed
        rows[v].extend(batch)
for v,z in rows.items():
    with (lab/f'multi-{v}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=z[0])
        w.writeheader()
        w.writerows(z)
    for a,b in zip(z,rows[v.split('-')[0]]):
        assert all(a[k]==b[k] for k in a if k not in ('ns','max_ns','cache_hits','batch_seconds'))
    def total(k):return sum(int(x[k]) for x in z)
    print(v,len(z),total('decisions'),round(total('ns')/total('decisions')/1e6,4),round(total('cache_hits')/total('eval'),4),total('score')/len(z),round(len(z)/sum(x['batch_seconds'] for x in z[::16]),3))
