from pathlib import Path
import subprocess as sp
from prepare import prepare
root=Path(__file__).resolve().parents[2]
lab=root/'engine/target/nnue-lab'
lab.mkdir(exist_ok=True)
prepare(root,lab)
p=lab/'src/a0.rs'
s=p.read_text()
sp.run(['cargo','build','--offline','--release','--example','expectimax'],cwd=lab,check=True)
p.write_text(s.replace('    pub fn load(','''    pub fn reference(&self)->Self{Self{w:self.w.clone(),q:None,quantized:None}}
    pub fn load('''))
p=lab/'examples/audit.rs'
s=(lab/'examples/expectimax.rs').read_text().replace('let mut times =', '''let fp=model.reference();
let mut oracle=Search::new(&fp,Policy::ZeroRoll);
let (mut err,mut count,mut disagree,mut multi)=(0f64,0,0,0);
let mut times =''').replace('tree.reset();','tree.reset();oracle.reset();').replace('nodes += d.stats.nodes;', '''let r=oracle.decide(&s).unwrap();
if r.candidates.len()>1{multi+=1;disagree+=usize::from(r.best!=d.best);}
assert_eq!(d.candidates.len(),r.candidates.len());
for (a,b) in d.candidates.iter().zip(&r.candidates){
assert_eq!(a.0,b.0);err+=(a.1-b.1).abs() as f64;count+=1;}
nodes += d.stats.nodes;''').replace('s.apply_legal_action_fast(d.candidates[d.best].0);','s.apply_legal_action_fast(r.candidates[r.best].0);')
p.write_text(s.replace('    println!(\n        "{seed}', '    eprintln!("audit {err} {count} {disagree} {multi}");\n    println!(\n        "{seed}'))
# Audit incremental scores against a fresh integer accumulator at each leaf.
p=lab/'src/a0.rs'
p.write_text(p.read_text().replace('if let Some(q)=&self.q{return q.run(x,&mut _acc.int)}','''if let Some(q)=&self.q{
 let y=q.run(x,&mut _acc.int);
 assert_eq!(y.to_bits(),q.run(x,&mut Default::default()).to_bits());
 return y
}'''))
sp.run(['cargo','build','--offline','--release','--example','audit'],cwd=lab,check=True)
