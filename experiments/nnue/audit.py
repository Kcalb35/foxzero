import subprocess,os
for v in (16,8):
 p=subprocess.run(['engine/target/nnue-lab/target/release/examples/audit.exe','models/zero-roll-s101-V74.bin','9000000','1800','6','zero','81000000'],env=dict(os.environ,FOX_BITS=str(v)),capture_output=True,text=True,check=True)
 rows=[line.split()[1:] for line in p.stderr.splitlines() if line.startswith('audit ')]
 assert len(rows)==1800
 err,n,d,m=[sum(map(float,k)) for k in zip(*rows)]
 print(v,err/n,n,d,m,d/m)
