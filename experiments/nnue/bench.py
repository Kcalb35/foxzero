from pathlib import Path
import subprocess as sp,os,csv,statistics as st,sys
root=Path(__file__).resolve().parents[2]
os.chdir(root)
lab=Path('engine/target/nnue-lab')
exe=lab/'target/release/examples/expectimax.exe'
for mode,n in [('zero',200),('10000nodes',4)]:
 rows={v:[] for v in [0,16,8]}
 for i in range(9):
  for v in sorted(rows,key=lambda v:([0,16,8].index(v)+i)%3):
   env=os.environ.copy()
   env.pop('FOX_BITS',None)
   if v:env['FOX_BITS']=str(v)
   raw=sp.check_output([exe,'models/zero-roll-s101-V74.bin',str(9000000+n*i),str(n),'1',mode,str(81000000+n*i)],env=env,stderr=sp.DEVNULL,text=True)
   rows[v].extend(csv.DictReader(raw.splitlines()))
 for v,z in rows.items():
  with open(lab/f'{mode}-{v}.csv','w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=z[0]);w.writeheader();w.writerows(z)
  assert [x['seed'] for x in z]==[x['seed'] for x in rows[0]]
  d=[int(a['score'])-int(b['score']) for a,b in zip(z,rows[0])]
  s=lambda k:sum(int(x[k]) for x in z)
  print(mode,v,len(z),s('score')/len(z),st.mean(d),1.96*st.stdev(d)/len(d)**.5,s('ns')/s('decisions')/1000,s('ns')/s('nodes'),s('eval')/s('decisions'),flush=True)
