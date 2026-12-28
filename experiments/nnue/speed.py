from pathlib import Path
import csv,os,subprocess as sp,shutil,statistics as st
root=Path(__file__).resolve().parents[2]
os.chdir(root)
lab=Path('engine/target/nnue-lab')
out=lab/'speed'
out.mkdir(parents=True,exist_ok=True)
def build(label):
 sp.run(['cargo','build','--offline','--release','--example','expectimax'],cwd=lab,check=True)
 shutil.copy(lab/'target/release/examples/expectimax.exe',out/(label+'.exe'))
sp.run(['cargo','build','--release','--manifest-path','engine/Cargo.toml','--example','expectimax'],check=True)
shutil.copy('engine/target/release/examples/expectimax.exe',out/'fp.exe')
sp.run(['.venv/Scripts/python.exe','experiments/nnue/build.py'],check=True)
shutil.copy(lab/'target/release/examples/expectimax.exe',out/'int.exe')
p=lab/'src/a0.rs'
s=p.read_text()
s=s[:s.index('    pub(crate) fn cached_score')]+'''    pub(crate) fn cached_score(&self,x:&Features,_a:&mut Accumulator)->f32{
        if is_x86_feature_detected!("avx"){return unsafe{self.score_avx(x)}}
        self.score_inner(x)
    }
'''+s[s.rindex('    #[cfg(target_arch',0,s.index('    fn sparse_score')):]
p.write_text(s.replace('if std::is_x86_feature_detected!("avx2")','if false'))
build('old')
for mode,n,variants in [('greedy',200,['fp','int']),('zero',250,['old','fp','int']),('10000nodes',4,['fp','int']),('50000nodes',1,['fp','int']),('10ms',2,['fp','int'])]:
 rows={v:[] for v in variants}
 for i in range(6):
  for v in variants[i%len(variants):]+variants[:i%len(variants)]:
   raw=sp.check_output([out/(v+'.exe'),'models/zero-roll-s101-V74.bin',str(9000000+n*i),str(n),'1',mode,str(81000000+n*i)],env=dict(os.environ,FOX_BITS='16'),stderr=sp.DEVNULL,text=True)
   rows[v].extend(csv.DictReader(raw.splitlines()))
 for v,z in rows.items():
  with open(out/f'{mode}-{v}.csv','w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=z[0]);w.writeheader();w.writerows(z)
  d=[int(a['score'])-int(b['score']) for a,b in zip(z,rows['fp'])]
  total=lambda k:sum(int(x[k]) for x in z)
  print(mode,v,len(z),total('decisions'),*[round(total(k)/total('decisions'),3) for k in ('ns','nodes','eval','throws','fallback','completed')],round(total('score')/len(z),3),round(st.mean(d),3),round(1.96*st.stdev(d)/len(d)**.5,3),flush=True)
