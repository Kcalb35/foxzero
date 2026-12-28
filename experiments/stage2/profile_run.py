from pathlib import Path
import csv,shutil,subprocess as sp,json
here=Path(__file__).resolve().parent.parent/'search-profile'
root=here.parents[1]
lab=root/'engine/target/stage2/profile'
lab.mkdir(parents=True,exist_ok=True)
for d in ['src','examples']:
    shutil.copytree(lab.parent/'base'/d,lab/d,dirs_exist_ok=True)
for f in ['Cargo.toml','Cargo.lock','game.json']:
    shutil.copy(root/'engine'/f,lab)
def build(name):
    sp.run(['cargo','build','--offline','--release','--example','expectimax'],cwd=lab,check=True)
    shutil.copy(lab/'target/release/examples/expectimax.exe',lab/(name+'.exe'))
build('base')
shutil.copy(here/'sample.rs',lab/'src/sample.rs')
p=lab/'src/search.rs'
s='#[path="sample.rs"] pub mod sample;\nuse sample::{tag,span};\n'+p.read_text()
def rep(a,b):
    global s
    assert a in s,a
    s=s.replace(a,b)
for k,expr in [(2,'s.apply_legal_action_fast(a)'),(3,'self.cache.get(&s)'),(4,'self.cache.insert(s, v)'),(5,'s.action_list()'),(6,'Vec::with_capacity(list.len())'),(7,'self.model.afterstate(&s)')]:
    rep(expr,f'span({k},||{expr})')
rep('        if self.estimates.is_empty() {\n            return Ok(self\n                .model\n                .cached_score(&crate::a0::encode(s)?, &mut self.accumulator));','''        if self.estimates.is_empty() {
            let x=span(8,||crate::a0::encode(s))?;
            return Ok(span(9,||self.model.cached_score(&x,&mut self.accumulator)));''')
rep('let key = s.estimate_key();', 'tag(10);let key = s.estimate_key();')
rep('return match self.boundary_scores.entry(s.estimate_key())', 'return match span(15,||self.boundary_scores.entry(s.estimate_key()))')
rep('let v = self\n                        .model\n                        .cached_score(&crate::a0::encode(&s)?, &mut self.accumulator);','let x=span(8,||crate::a0::encode(&s))?;let v=span(9,||self.model.cached_score(&x,&mut self.accumulator));')
rep('e.insert(v);','span(15,||e.insert(v));')
rep('self.estimate_hits += 1;', 'self.estimate_hits += 1;tag(1);')
rep('let v = self\n            .model\n            .cached_score(&crate::a0::encode(s)?, &mut self.accumulator);','''let x=span(8,||crate::a0::encode(s))?;
        let v=span(9,||self.model.cached_score(&x,&mut self.accumulator));''')
rep('self.estimates[index] = Some((key, v));','span(10,||self.estimates[index] = Some((key,v)));')
rep('span(4,||self.cache.insert(s, v))','span(if self.cache.len()==self.cache.capacity(){14}else{4},||self.cache.insert(s, v))')
p.write_text(s)
p=lab/'src/one_roll.rs'
s=p.read_text()
rep('self.leaf.reset();','span(11,||self.leaf.reset());')
rep('let result = self.leaf.best_value(&child);','let result = self.leaf.best_value(&child);tag(13);')
rep('let mut decision = self.decide(s)?;', 'let mut decision=self.decide(s)?;tag(13);')
rep('m.count += 1;\n                        continue;', 'm.count += 1;tag(13);\n                        continue;')
rep('span(11,||self.leaf.reset());','sample::leaf(true);span(11,||self.leaf.reset());')
rep('best_value(&child);tag(13);','best_value(&child);tag(13);sample::leaf(false);')
p.write_text(s)
p=lab/'examples/expectimax.rs'
s='use foxzero::search::sample::{tag,start as sampler};\n'+p.read_text()
rep('let next = AtomicUsize','assert_eq!(workers,1);let handle=sampler();let next = AtomicUsize')
rep('eprintln!("{mode}', 'tag(99);eprintln!("{:?}",handle.join().unwrap());eprintln!("{mode}')
rep('let now = Instant::now();','let now = Instant::now();tag(1);')
rep('times.push(now.elapsed().as_nanos());','tag(0);times.push(now.elapsed().as_nanos());')
# Exclude the extra diagnostic zero-roll comparison after timing.
rep('        nodes += d.stats.nodes;', '        tag(0);nodes += d.stats.nodes;')
p.write_text(s)
build('sample')
for mode,n in [('zero',500),('50000nodes',4)]:
    for i in range(2):
        rows={}
        for v in ['base','sample'][::1-2*(i%2)]:
            r=sp.run([lab/(v+'.exe'),root/'models/zero-roll-s101-V74.bin',str(9000000+n*i),str(n),'1',mode,str(81000000+n*i),'--int16'],capture_output=True,text=True,check=True)
            rows[v]=list(csv.DictReader(r.stdout.splitlines()))
            if v=='sample':counts=json.loads(r.stderr.splitlines()[0])
        assert len(rows['base'])==len(rows['sample'])==n
        for a,b in zip(*rows.values()):
            assert all(a[k]==b[k] for k in a if k not in ('ns','max_ns'))
        def total(v,k):return sum(int(x[k]) for x in rows[v])
        print(mode,i,total('base','decisions'),total('base','ns'),total('sample','ns'),*counts,flush=True)