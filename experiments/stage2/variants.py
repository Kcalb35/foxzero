from bench import *
import sys
def variant(name):
    src=lab/'trial'
    shutil.copytree(lab/'base',src,dirs_exist_ok=True)
    def change(file,old,new):
        p=src/'src'/(file+'.rs')
        s=p.read_text()
        assert s.count(old)==1,old
        p.write_text(s.replace(old,new))
    def sea(x,y):change('search',x,y)
    def one(x,y):change('one_roll',x,y)
    def nn(x,y):change('nnue',x,y)
    if 'c' in name:
        sea('    simulated: bool,','    simulated: bool,\n    solved: Vec<Option<(State,f32,usize,usize)>>,')
        sea('            simulated: false,','            simulated: false,\n            solved:Vec::new(),')
        one('        leaf.simulated = true;', '''        leaf.simulated = true;
        if self.reuse_estimates {
            if self.solved.is_empty(){self.solved.resize(CAP,None);}
            leaf.solved=std::mem::take(&mut self.solved);
        }'''.replace('CAP','32768' if 'l' in name else '4096'))
        one('        drop(b);','        self.solved=std::mem::take(&mut b.leaf.solved);\n        drop(b);')
        one('                    self.leaf.reset();','''                    let index=if self.leaf.solved.is_empty(){None}else{
                        use std::hash::{Hash,Hasher};
                        let mut h=rustc_hash::FxHasher::default();
                        child.hash(&mut h);
                        let ix=h.finish() as usize & (self.leaf.solved.len()-1);
                        if let Some((key,v,nodes,d))=self.leaf.solved[ix] && key==child {
                            self.stats.nodes+=nodes;
                            self.stats.depth=self.stats.depth.max(depth+d);
                            self.stats.hits+=1;
                            self.throws+=1;
                            m.sum+=v as f64;
                            m.count+=1;
                            continue;
                        }
                        Some(ix)
                    };
                    self.leaf.reset();''')
        one('                    m.sum += result? as f64;','''                    let v=result?;
                    if let Some(ix)=index{self.leaf.solved[ix]=Some((child,v,st.nodes,st.depth));}
                    m.sum += v as f64;''')
    if 't' in name:
        # Direct-mapped first level; preserve all colliding entries in the overflow map.
        sea('    simulated: bool,','    simulated: bool,\n    small: Vec<Option<(State,f32,u64)>>,epoch:u64,')
        sea('            simulated: false,','            simulated: false,small:Vec::new(),epoch:0,')
        one('        leaf.simulated = true;','        leaf.simulated = true;leaf.small.resize(128,None);')
        sea('        self.cache.clear();','        self.cache.clear();self.epoch+=1;')
        sea('        if self.policy == Policy::ZeroRoll\n            && let','''        let slot=if self.small.is_empty(){None}else{
             use std::hash::{Hash,Hasher};
             let mut h=rustc_hash::FxHasher::default();
             s.hash(&mut h);
             let idx=h.finish() as usize & 127;
             if let Some((k,v,g))=self.small[idx] && g==self.epoch && k==s{self.stats.hits+=1;return Ok(v)}
             Some(idx)
        };
        if self.policy == Policy::ZeroRoll
            && (slot.is_none() || !self.cache.is_empty())
            && let''')
        sea('            self.cache.insert(s, v);','''            if let Some(i)=slot && self.small[i].is_none_or(|(_,_,g)|g!=self.epoch){self.small[i]=Some((s,v,self.epoch));}else{self.cache.insert(s,v);}''')
    if 'k' in name:
        # Exact packed state with a full stack; no length truncation.
        p=src/'src/solo.rs'
        p.write_text(p.read_text()+"""
impl State {
    pub(crate) fn tt_key(&self)->[u64;6]{
        let [a,b,c,d,e,f]=self.dice;
        [self.orange.0|((self.yellow as u64)<<48), self.purple.0|((self.blue as u64)<<48),
         u64::from_le_bytes([a,b,c,d,e,f,self.tray,self.pool]),
         u64::from_le_bytes([self.round,self.phase as u8 | (self.passive as u8)<<2 | self.pending.len<<3,self.attempts,self.used,self.rerolls,self.extras,self.green,0]),
         u64::from_le_bytes(self.pending.items[..8].try_into().unwrap()),
         u64::from_le_bytes(self.pending.items[8..].try_into().unwrap())]
    }
}""")
        sea('cache: FxHashMap<State, f32>', 'cache: FxHashMap<[u64;6],f32>')
        sea('self.cache.get(&s)','self.cache.get(&s.tt_key())')
        sea('self.cache.insert(s, v);','self.cache.insert(s.tt_key(),v);')
    if 'f' in name:
        nn('''            let mut active = [0i16; 128];
            for j in 0..128 {
                active[j] = c.a[j].wrapping_add(self.bias[j]).max(0);
            }
            for i in (0..128).step_by(2) {
                let pair = active[i] as i32 | ((active[i + 1] as i32) << 16);

                let v = _mm256_set1_epi32(pair);''','''            for block in (0..128).step_by(16) {
                let sums=_mm256_loadu_si256(c.a.as_ptr().add(block).cast());
                let bias=_mm256_loadu_si256(self.bias.as_ptr().add(block).cast());
                let active=_mm256_max_epi16(_mm256_add_epi16(sums,bias),_mm256_setzero_si256());
                for lane in 0..8{
                let i=block+2*lane;
                let v=_mm256_permutevar8x32_epi32(active,_mm256_set1_epi32(lane as i32));''')
        nn('            let mut y = self.end;', '            }\n            let mut y = self.end;')
    if 'b' in name:
        # Compute activations as four contiguous packed dot product blocks per 8 output lanes.
        nn('            let mut y = self.end;', '''            let mut sum=_mm256_setzero_si256();
            for j in (0..32).step_by(8){
                let vals=_mm256_max_epi32(_mm256_loadu_si256(b.as_ptr().add(j).cast()),_mm256_setzero_si256());
                let w=_mm256_loadu_si256(self.out.as_ptr().add(j).cast());
                let even=_mm256_mul_epi32(vals,w);
                let odd=_mm256_mul_epi32(_mm256_srli_epi64::<32>(vals),_mm256_srli_epi64::<32>(w));
                sum=_mm256_add_epi64(sum,_mm256_add_epi64(even,odd));
            }
            let lanes:[i64;4]=std::mem::transmute(sum);
            let y=self.end+lanes.iter().sum::<i64>();''')
        nn('''            for j in 0..32 {
                y += i64::from(b[j].max(0)) * i64::from(self.out[j]);
            }''','')
    build(src,name)
if __name__=='__main__':
    for k in sys.argv[1:]:variant(k)
