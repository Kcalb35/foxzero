# Run after speed.py, using its isolated lab.
from pathlib import Path
import subprocess as sp,os
os.chdir(Path(__file__).resolve().parents[2])
lab=Path('engine/target/nnue-lab')
p=lab/'src/a0.rs'
s=p.read_text()
i=s.index('    pub(crate) fn cached_score')
s=s[:i]+'    pub(crate) fn cached_score'+Path('engine/src/a0.rs').read_text().split('    pub(crate) fn cached_score')[1]
s=s.replace('if false {','if std::is_x86_feature_detected!("avx2") {')
i=s.index('    #[target_feature(enable = "avx2")]\n    fn sparse_score')
j=s.index('        let mut b =',i)
first=s[i:j].replace('fn sparse_score','fn first')+'        std::hint::black_box(&a);a[0]\n    }\n'
s=s[:i]+first+s[i:]
p.write_text(s+'''
thread_local!{
static DATA:std::cell::RefCell<Vec<State>>=Default::default();
static TIME:std::cell::RefCell<[u128;7]>=Default::default();
}
pub fn report(){TIME.with_borrow(|t|eprintln!("{t:?}"));}
impl Model {
pub(crate) fn sample(&self,state:State){
 use std::hint::black_box as bb;
 use std::time::Instant;
 DATA.with_borrow_mut(|v|{
 v.push(state);
 if v.len()!=1024{return}
 let mut t=[0;7];
 let mut buf=vec![[0;160];1024];
 let start=Instant::now();
 for (s,x) in v.iter().zip(&mut buf){*x=encode(bb(s)).unwrap();}
 t[0]=start.elapsed().as_nanos();
 let q=self.q.as_ref().unwrap();
 let mut acc=Accumulator::default();
 macro_rules! bench {($i:expr,$f:expr)=>{{
 let start=Instant::now();
 for x in &buf {bb(($f)(bb(x)));}
 t[$i]=start.elapsed().as_nanos();
 }}}
 unsafe{
 bench!(1,|x|self.score_avx(x));
 bench!(2,|x|self.first(x,Some(&mut acc)));
 bench!(3,|x|self.cached_score(x,&mut acc));
 bench!(4,|x|q.first(x,&mut acc.int));
 bench!(5,|x|q.run(x,&mut acc.int));
 }
 t[6]=1024;
 TIME.with_borrow_mut(|a|for i in 0..7{a[i]+=t[i]});
 v.clear();
 });
}
}
''')
p=lab/'src/integer.rs'
s=Path('experiments/nnue/integer.rs').read_text()
i=s.index('    #[target_feature')
j=s.index('            let mut b =',i)
p.write_text(s[:i]+s[i:j].replace('unsafe fn eval','pub unsafe fn first')+'std::hint::black_box(&c.a);0.0}}\n'+s[i:])
p=lab/'src/search.rs'
p.write_text(Path('engine/src/search.rs').read_text().replace('self.model.cached_score','self.model.sample(s); self.model.cached_score'))
p=lab/'examples/layers.rs'
p.write_text(Path('engine/examples/expectimax.rs').read_text().replace('if j >= n {','if j >= n {foxzero::a0::report();'))
sp.run(['cargo','build','--release','--offline','--example','layers'],cwd=lab,check=True)
for i in range(3):
 sp.run([lab/'target/release/examples/layers.exe','models/zero-roll-s101-V74.bin',str(9000000+500*i),'500','1','zero','81000000'],env=dict(os.environ,FOX_BITS='16'),stdout=sp.DEVNULL,check=True)
