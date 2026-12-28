from pathlib import Path
import shutil
import subprocess as sp

def prepare(root,lab):
    for d in ['src','examples']:
        shutil.copytree(root/'engine'/d,lab/d,dirs_exist_ok=True)
    for f in ['Cargo.toml','Cargo.lock','game.json']:
        shutil.copy(root/'engine'/f,lab)
    # Historical instrumentation targets the pre-optimization search layout.
    sp.run(['git','apply','--ignore-space-change','--directory='+lab.relative_to(root).as_posix(),
            root/'experiments/search-speed/baseline.patch'],cwd=root,check=True)
    shutil.copy(Path(__file__).with_name('integer.rs'),lab/'src/integer.rs')
    p=lab/'src/a0.rs'
    # Preserve the original experiment's independent integer implementation.
    ex=lab/'examples/expectimax.rs'
    ex.write_text(ex.read_text().replace('tree.set_roll_cache(reuse);','let _ = reuse; tree.set_roll_cache(false);'))
    s=p.read_text().replace('pub struct Model {','#[path="integer.rs"] mod integer;\npub struct Model { q:Option<integer::Net>,').replace('struct Accumulator {','struct Accumulator { int:integer::Acc,').replace('            w,','            q: std::env::var("FOX_BITS").ok().map(|b|integer::Net::new(&w,b.parse().unwrap())), w,',1)
    s=s.replace('pub fn score(&self, x: &Features) -> f32 {','''pub fn score(&self, x: &Features) -> f32 {
     if let Some(q)=&self.q{return q.run(x,&mut Default::default())}''').replace('_acc: &mut Accumulator) -> f32 {','''_acc: &mut Accumulator) -> f32 {
     if let Some(q)=&self.q{return q.run(x,&mut _acc.int)}''')
    p.write_text(s)
