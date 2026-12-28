use super::{Net, Value, boundary, features};
use crate::solo::{Action, Phase, State};
use crate::{Engine, solo::Solo};
use rustc_hash::FxHashMap;

pub struct Decision {
    pub candidates: Vec<(Action, Value)>,
    pub best: usize,
    /// Bit i distinguishes a searched finalist from a direct estimate.
    pub refined: u32,
}

pub struct Tree<'a> {
    pub(super) net: &'a Net,
    pub(super) premium: f32,
    inner: FxHashMap<[u64; 4], Value>,
    leaves: FxHashMap<[u64; 3], Value>,
    prefix: super::net::Prefix,
    pub(super) frontier: Vec<(State, Value)>,
    pub(super) collect: bool,
    pub evaluations: u64,
    pub nodes: u64,
}

impl<'a> Tree<'a> {
    pub fn new(net: &'a Net, premium: f32) -> Self {
        Self {
            net,
            premium,
            inner: Default::default(),
            leaves: Default::default(),
            prefix: Default::default(),
            frontier: Vec::new(),
            collect: false,
            evaluations: 0,
            nodes: 0,
        }
    }
    pub fn reset(&mut self) {
        self.inner.clear();
        self.leaves.clear();
        self.frontier.clear();
    }
    /// Optional training access to distinct candidate boundaries. There is
    /// no lookahead here. Call reset before the next real roll.
    pub fn collect_boundaries(&mut self) {
        self.collect = true;
    }
    pub fn alternatives(&mut self) -> &mut [(State, Value)] {
        &mut self.frontier
    }
    pub fn evaluate(&mut self, s: &State) -> Value {
        self.value(s)
    }
    pub(super) fn value(&mut self, s: &State) -> Value {
        self.nodes += 1;
        if s.phase == Phase::End {
            return Value::terminal(Solo.final_score(s).unwrap());
        }
        if boundary(s) {
            return *self.leaves.entry(s.estimate_key()).or_insert_with(|| {
                self.evaluations += 1;
                let v = self
                    .net
                    .cached(&features(s, self.net.margin), &mut self.prefix);
                if self.collect {
                    self.frontier.push((*s, v));
                }
                v
            });
        }
        let key = s.interior_key();
        if let Some(v) = key.and_then(|k| self.inner.get(&k)) {
            return *v;
        }
        let mut high = f32::NEG_INFINITY;
        let mut best = Value::default();
        for &a in s.action_list().as_slice() {
            let mut child = *s;
            child.apply_legal_action_fast(a);
            let v = self.value(&child);
            let u = v.utility(self.premium);
            if u > high {
                high = u;
                best = v;
            }
        }
        debug_assert!(high.is_finite());
        if let Some(k) = key {
            self.inner.insert(k, best);
        }
        best
    }
    /// Resolve all visible choices first, even if a bonus is pending in Roll.
    pub fn decide(&mut self, s: &State) -> Decision {
        let list = s.action_list();
        assert!(!list.is_empty());
        let mut candidates = Vec::with_capacity(list.len());
        let mut high = f32::NEG_INFINITY;
        let mut best = 0;
        for (i, &a) in list.as_slice().iter().enumerate() {
            let mut child = *s;
            child.apply_legal_action_fast(a);
            let v = self.value(&child);
            candidates.push((a, v));
            let u = v.utility(self.premium);
            if u > high {
                high = u;
                best = i;
            }
        }
        Decision {
            candidates,
            best,
            refined: 0,
        }
    }
}
