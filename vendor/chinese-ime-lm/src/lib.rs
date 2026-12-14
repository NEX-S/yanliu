//! Character language-model inference and session-local scoring caches.
//! Callers select comparable candidates and combine model scores with engine evidence.

mod weights;

use std::collections::HashMap;
use std::sync::Arc;

use weights::{Tensor, Weights};

fn log_softmax_terms(logits: &[f32]) -> (f32, f64) {
    let mut highest = f32::NEG_INFINITY;
    for logit in logits.iter() {
        highest = highest.max(*logit);
    }
    let sum: f64 = logits
        .iter()
        .map(|logit| f64::from((logit - highest).exp()))
        .sum();
    (highest, sum.ln())
}

/// Stable terminal normalization; retain f32 exp, accumulate and subtract in f64.
fn log_softmax_in_place(logits: &mut [f32]) {
    let (highest, lnsum) = log_softmax_terms(logits);
    for logit in logits.iter_mut() {
        *logit = ((f64::from(*logit) - f64::from(highest)) - lnsum) as f32;
    }
}

impl Tensor {
    fn write_gemm(&self, mut x: &[f32], width: usize, outputs: usize, mut out: &mut [f32]) {
        match self {
            Tensor::Float(values) => {
                for (source, target) in x.chunks_exact(width).zip(out.chunks_exact_mut(outputs)) {
                    for (row, slot) in values.chunks_exact(width).zip(target) {
                        *slot = dot(source, row);
                    }
                }
            }
            Tensor::Quantized { values, scales } => {
                // Eight independent sums per tile. Share each weight conversion across inputs.
                while !x.is_empty() {
                    let rows = match x.len() / width {
                        1 => quantized::<1, 8>(x, values, scales, width, outputs, out),
                        2 | 3 => quantized::<2, 4>(x, values, scales, width, outputs, out),
                        _ => quantized::<4, 2>(x, values, scales, width, outputs, out),
                    };
                    x = &x[rows * width..];
                    out = &mut out[rows * outputs..];
                }
            }
        }
    }
}

const UNK: u32 = 1;
const BOS: u32 = 2;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("model file is truncated")]
    Truncated,
    #[error("model header: {0}")]
    Header(String),
    #[error("model is missing tensor {0}")]
    MissingTensor(String),
    #[error("model is missing metadata {0}")]
    MissingMetadata(String),
    #[error("model geometry: {0}")]
    Geometry(String),
}

#[derive(Debug, Clone, Copy, serde::Deserialize)]
struct Config {
    vocab: usize,
    n_layer: usize,
    n_head: usize,
    n_embd: usize,
    context: usize,
}

struct Block {
    ln1_weight: Vec<f32>,
    ln1_bias: Vec<f32>,
    qkv_weight: Tensor,
    qkv_bias: Vec<f32>,
    proj_weight: Tensor,
    proj_bias: Vec<f32>,
    ln2_weight: Vec<f32>,
    ln2_bias: Vec<f32>,
    fc_weight: Tensor,
    fc_bias: Vec<f32>,
    out_weight: Tensor,
    out_bias: Vec<f32>,
}

pub struct SentenceModel {
    config: Config,
    index: HashMap<char, u32>,
    token: Tensor,
    position: Vec<f32>,
    blocks: Vec<Block>,
    final_weight: Vec<f32>,
    final_bias: Vec<f32>,
    attribution: String,
    license: String,
}

impl std::fmt::Debug for SentenceModel {
    /// The shape and provenance, never the weights: they run to tens of millions of values and
    /// nothing useful is learned from seeing them.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SentenceModel")
            .field("vocab", &self.config.vocab)
            .field("n_layer", &self.config.n_layer)
            .field("n_head", &self.config.n_head)
            .field("n_embd", &self.config.n_embd)
            .field("context", &self.config.context)
            .field("attribution", &self.attribution)
            .finish()
    }
}

impl std::fmt::Debug for Reranker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Reranker")
            .field("model", &self.model)
            .field("prefix_cached", &self.cached.is_some())
            .finish()
    }
}

/// The per-layer keys and values for a prefix, so that scoring several candidates against the same
/// committed text runs the prefix once instead of once per candidate.
pub struct Prefix {
    /// Each token owns [key, value] for all layers. Siblings only copy the handles.
    history: Vec<Arc<[f32]>>,
    /// Log probabilities from this prefix state, reused for every candidate opening.
    last_distribution: Vec<f32>,
    /// Sum in reading order, independent of which earlier branches were cached.
    score: f32,
}

// Context rows see earlier rows in the batch; candidate branches are independent.
enum Histories<'a> {
    Context(&'a mut [Arc<[f32]>]),
    Branches(&'a mut [Prefix]),
}

impl SentenceModel {
    pub fn load(bytes: &[u8]) -> Result<Self, ModelError> {
        let mut weights = Weights::parse(bytes)?;
        let config: Config = serde_json::from_str(weights.metadata("config")?)
            .map_err(|error| ModelError::Header(error.to_string()))?;
        let vocabulary: Vec<String> = serde_json::from_str(weights.metadata("vocab")?)
            .map_err(|error| ModelError::Header(error.to_string()))?;
        let attribution = weights
            .metadata("attribution")
            .unwrap_or_default()
            .to_owned();
        let license = weights.metadata("license").unwrap_or_default().to_owned();

        // Every dimension below is multiplied out while checking the tensors, and all of them come
        // from the file. Bounding them here means the later arithmetic cannot overflow, which is
        // simpler to be sure of than checking each multiplication.
        const LARGEST: usize = 1 << 20;
        if config.vocab > LARGEST
            || config.n_layer > LARGEST
            || config.n_embd > LARGEST
            || config.context > LARGEST
        {
            return Err(ModelError::Geometry(
                "a dimension is larger than any real model".into(),
            ));
        }
        // `%` rather than `is_multiple_of`, which needs a far newer compiler than anything else here.
        if config.n_head == 0 || config.n_embd == 0 || config.n_embd % config.n_head != 0 {
            return Err(ModelError::Geometry(format!(
                "{} channels do not divide into {} heads",
                config.n_embd, config.n_head
            )));
        }
        if config.vocab <= BOS as usize || config.context == 0 {
            return Err(ModelError::Geometry("no space for BOS".into()));
        }
        if vocabulary.len() != config.vocab {
            return Err(ModelError::Geometry(format!(
                "vocabulary holds {} tokens but the configuration says {}",
                vocabulary.len(),
                config.vocab
            )));
        }

        let index = vocabulary
            .iter()
            .enumerate()
            .filter_map(|(id, token)| {
                let mut chars = token.chars();
                match (chars.next(), chars.next()) {
                    // Reserved tokens are spelled `<pad>` and are addressed by constant, not by text.
                    (Some(ch), None) => Some((ch, id as u32)),
                    _ => None,
                }
            })
            .collect();

        let mut blocks = Vec::with_capacity(config.n_layer);
        for layer in 0..config.n_layer {
            let name = |suffix: &str| format!("blocks.{layer}.{suffix}");
            blocks.push(Block {
                ln1_weight: weights.take(&name("ln1.weight"))?,
                ln1_bias: weights.take(&name("ln1.bias"))?,
                qkv_weight: weights.take_tensor(&name("qkv.weight"))?,
                qkv_bias: weights.take(&name("qkv.bias"))?,
                proj_weight: weights.take_tensor(&name("proj.weight"))?,
                proj_bias: weights.take(&name("proj.bias"))?,
                ln2_weight: weights.take(&name("ln2.weight"))?,
                ln2_bias: weights.take(&name("ln2.bias"))?,
                fc_weight: weights.take_tensor(&name("fc.weight"))?,
                fc_bias: weights.take(&name("fc.bias"))?,
                out_weight: weights.take_tensor(&name("out.weight"))?,
                out_bias: weights.take(&name("out.bias"))?,
            });
        }

        let model = Self {
            config,
            index,
            token: weights.take_tensor("tok.weight")?,
            position: weights.take("pos.weight")?,
            blocks,
            final_weight: weights.take("ln_f.weight")?,
            final_bias: weights.take("ln_f.bias")?,
            attribution,
            license,
        };
        model.check_geometry()?;
        Ok(model)
    }

    fn check_geometry(&self) -> Result<(), ModelError> {
        let Config {
            vocab,
            n_embd,
            context,
            ..
        } = self.config;
        let expect = |name: &str, actual: usize, wanted: usize| {
            (actual == wanted).then_some(()).ok_or_else(|| {
                ModelError::Geometry(format!("{name} holds {actual}, wanted {wanted}"))
            })
        };
        expect("tok.weight", self.token.len(), vocab * n_embd)?;
        expect("pos.weight", self.position.len(), context * n_embd)?;
        expect("ln_f.weight", self.final_weight.len(), n_embd)?;
        for (layer, block) in self.blocks.iter().enumerate() {
            expect(
                &format!("blocks.{layer}.qkv"),
                block.qkv_weight.len(),
                3 * n_embd * n_embd,
            )?;
            expect(
                &format!("blocks.{layer}.proj"),
                block.proj_weight.len(),
                n_embd * n_embd,
            )?;
            expect(
                &format!("blocks.{layer}.fc"),
                block.fc_weight.len(),
                4 * n_embd * n_embd,
            )?;
            expect(
                &format!("blocks.{layer}.out"),
                block.out_weight.len(),
                4 * n_embd * n_embd,
            )?;
        }
        Ok(())
    }

    /// The corpus attribution carried in the weights file. Both corpora require it to travel with a
    /// model trained on them, which is why it lives in the file rather than beside it.
    pub fn attribution(&self) -> &str {
        &self.attribution
    }

    /// The licence of the **weights**, as an SPDX identifier, which is not the licence of the code
    /// that produced them. Empty when the file does not say — older files do not, and a caller that
    /// needs to know should treat silence as unknown rather than as permission.
    pub fn license(&self) -> &str {
        &self.license
    }

    pub fn context_length(&self) -> usize {
        self.config.context
    }

    pub fn contains_character(&self, character: char) -> bool {
        self.index.contains_key(&character)
    }

    /// Probability of a known character after this prefix; unknowns do not become UNK paths.
    pub fn next_log_probability(&self, prefix: &Prefix, character: char) -> Option<f32> {
        self.index
            .get(&character)
            .map(|&token| prefix.last_distribution[token as usize])
    }

    fn empty_token(&self) -> Arc<[f32]> {
        vec![0.0; 2 * self.config.n_embd * self.blocks.len()].into()
    }

    /// Each row has its own KV history; only weight reads are shared.
    fn advance(&self, branches: &[(&Prefix, u32)]) -> Vec<Prefix> {
        let n_embd = self.config.n_embd;
        let mut x = Vec::with_capacity(branches.len() * n_embd);
        let mut advanced = Vec::with_capacity(branches.len());
        for &(prefix, token) in branches {
            let offset = prefix.history.len();
            assert!(offset < self.config.context);
            self.embed(token, offset, &mut x);
            let mut history = Vec::with_capacity(offset + 1);
            history.extend_from_slice(&prefix.history);
            history.push(self.empty_token());
            advanced.push(Prefix {
                history,
                last_distribution: Vec::new(),
                score: prefix.score + prefix.last_distribution[token as usize],
            });
        }
        self.transform(&mut x, Histories::Branches(&mut advanced));
        let logits = self.distributions(&x);
        for (prefix, distribution) in advanced
            .iter_mut()
            .zip(logits.chunks_exact(self.config.vocab))
        {
            prefix.last_distribution = distribution.to_vec();
        }
        advanced
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        text.chars()
            .map(|ch| self.index.get(&ch).copied().unwrap_or(UNK))
            .collect()
    }

    #[cfg(test)]
    fn score(&self, context: &str, candidates: &[&str]) -> Vec<f32> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let longest = candidates
            .iter()
            .map(|text| text.chars().count())
            .max()
            .unwrap_or(0);
        let prefix = self.prefix_tokens(context, longest);
        candidates
            .iter()
            .map(|text| {
                let mut tokens = prefix.clone();
                let mut total = 0.0;
                for token in self
                    .encode(text)
                    .into_iter()
                    .take(self.config.context - prefix.len())
                {
                    total += self.run_prefix(&tokens).last_distribution[token as usize];
                    tokens.push(token);
                }
                if tokens.len() == prefix.len() {
                    f32::NEG_INFINITY
                } else {
                    total / (tokens.len() - prefix.len()) as f32
                }
            })
            .collect()
    }

    /// The committed text as tokens, opened with `BOS` and trimmed to leave room for the longest
    /// candidate.
    ///
    /// The position table is the hard limit on sequence length, so the context yields rather than
    /// the candidate: a truncated candidate would be scored on text the user did not type, whereas
    /// a truncated context only weakens the conditioning.
    fn prefix_tokens(&self, context: &str, longest: usize) -> Vec<u32> {
        let room = self.config.context.saturating_sub(longest + 1);
        let encoded = self.encode(context);
        let start = encoded.len().saturating_sub(room);
        let mut tokens = Vec::with_capacity(encoded.len() - start + 1);
        tokens.push(BOS);
        tokens.extend_from_slice(&encoded[start..]);
        tokens
    }

    fn embed(&self, token: u32, position: usize, x: &mut Vec<f32>) {
        let n = self.config.n_embd;
        let index = token as usize;
        let span = index * n..(index + 1) * n;
        let positions = &self.position[position * n..(position + 1) * n];
        match &self.token {
            Tensor::Float(values) => {
                x.extend(values[span].iter().zip(positions).map(|(v, p)| v + p))
            }
            Tensor::Quantized { values, scales } => {
                let scale = scales[index];
                x.extend(
                    values[span]
                        .iter()
                        .zip(positions)
                        .map(|(&v, p)| f32::from(v) * scale + p),
                );
            }
        }
    }

    fn run_prefix(&self, tokens: &[u32]) -> Prefix {
        let n = self.config.n_embd;
        let mut x = Vec::with_capacity(tokens.len() * n);
        for (position, &token) in tokens.iter().enumerate() {
            self.embed(token, position, &mut x);
        }
        let mut history: Vec<_> = tokens.iter().map(|_| self.empty_token()).collect();
        self.transform(&mut x, Histories::Context(&mut history));
        Prefix {
            history,
            last_distribution: self.distributions(&x[x.len() - n..]),
            score: 0.0,
        }
    }

    fn transform(&self, x: &mut [f32], mut histories: Histories<'_>) {
        let n_embd = self.config.n_embd;
        let mut scores = Vec::new();
        for (layer, block) in self.blocks.iter().enumerate() {
            let normed = layer_norm(x, &block.ln1_weight, &block.ln1_bias, n_embd);
            let qkv = linear(
                &normed,
                &block.qkv_weight,
                &block.qkv_bias,
                n_embd,
                3 * n_embd,
            );
            let mut attended = vec![0.0; x.len()];
            for (step, (row, out)) in qkv
                .chunks_exact(3 * n_embd)
                .zip(attended.chunks_exact_mut(n_embd))
                .enumerate()
            {
                let history = match &mut histories {
                    Histories::Context(tokens) => &mut tokens[..=step],
                    Histories::Branches(branches) => &mut branches[step].history[..],
                };
                self.attention(row, layer, history, &mut scores, out);
            }
            let projected = linear(
                &attended,
                &block.proj_weight,
                &block.proj_bias,
                n_embd,
                n_embd,
            );
            for (slot, value) in x.iter_mut().zip(projected) {
                *slot += value;
            }
            self.feed_forward(x, block);
        }
    }

    fn feed_forward(&self, x: &mut [f32], block: &Block) {
        let n_embd = self.config.n_embd;
        let normed = layer_norm(x, &block.ln2_weight, &block.ln2_bias, n_embd);
        let mut hidden = linear(
            &normed,
            &block.fc_weight,
            &block.fc_bias,
            n_embd,
            4 * n_embd,
        );
        for value in &mut hidden {
            *value = gelu(*value);
        }
        let out = linear(
            &hidden,
            &block.out_weight,
            &block.out_bias,
            4 * n_embd,
            n_embd,
        );
        for (slot, value) in x.iter_mut().zip(out) {
            *slot += value;
        }
    }

    fn distributions(&self, hidden: &[f32]) -> Vec<f32> {
        let width = self.config.n_embd;
        let vocab = self.config.vocab;
        let normed = layer_norm(hidden, &self.final_weight, &self.final_bias, width);
        let mut logits = vec![0.0; hidden.len() / width * vocab];
        self.token.write_gemm(&normed, width, vocab, &mut logits);
        for row in logits.chunks_exact_mut(vocab) {
            log_softmax_in_place(row);
        }
        logits
    }

    /// The last token is still private until all its layers have been written.
    fn attention(
        &self,
        qkv: &[f32],
        layer: usize,
        history: &mut [Arc<[f32]>],
        scores: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let n = self.config.n_embd;
        let width = n / self.config.n_head;
        let scale = 1.0 / (width as f32).sqrt();
        let at = 2 * layer * n;
        let last = Arc::get_mut(history.last_mut().unwrap()).unwrap();
        last[at..at + 2 * n].copy_from_slice(&qkv[n..]);
        scores.resize(history.len(), 0.0);
        for (head, target) in out.chunks_exact_mut(width).enumerate() {
            let base = head * width;
            let query = &qkv[base..base + width];
            let mut highest = f32::NEG_INFINITY;
            for (token, score) in history.iter().zip(scores.iter_mut()) {
                let key = &token[at + base..at + base + width];
                *score = dot(query, key) * scale;
                highest = highest.max(*score);
            }
            let mut sum = 0.0;
            for score in scores.iter_mut() {
                *score = (*score - highest).exp();
                sum += *score;
            }
            for (token, &score) in history.iter().zip(scores.iter()) {
                let weight = score / sum;
                let value = &token[at + n + base..at + n + base + width];
                for (slot, &item) in target.iter_mut().zip(value) {
                    *slot += weight * item;
                }
            }
        }
    }
}
// Parents are visited first. Each retained state contributes just its own new KV row.
impl Prefix {
    fn bytes(&self) -> usize {
        (self.last_distribution.len() + self.history.last().unwrap().len())
            * std::mem::size_of::<f32>()
            + std::mem::size_of_val(&self.history[..])
    }
}

const CACHE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
pub struct PrefixCache {
    states: HashMap<String, Arc<Prefix>>,
    bytes: usize,
}

impl PrefixCache {
    fn remember(&mut self, text: &str, state: &Arc<Prefix>) {
        if self.bytes + state.bytes() <= CACHE_BYTES {
            self.states.insert(text.into(), Arc::clone(state));
            self.bytes += state.bytes();
        }
    }
}

pub struct Reranker {
    model: Arc<SentenceModel>,
    cached: Option<(Vec<u32>, Prefix)>,
    prefixes: PrefixCache,
}

impl Reranker {
    pub fn new(model: Arc<SentenceModel>) -> Self {
        Self {
            model,
            cached: None,
            prefixes: PrefixCache::default(),
        }
    }

    pub fn model(&self) -> &Arc<SentenceModel> {
        &self.model
    }

    pub fn prefix(
        &mut self,
        context: &str,
        reserve: usize,
    ) -> Result<(&Self, &Prefix), ModelError> {
        if reserve >= self.model.config.context {
            return Err(ModelError::Geometry(format!(
                "{reserve} output characters leave no BOS position in a {}-position model",
                self.model.config.context
            )));
        }
        self.cache_prefix(context, reserve);
        Ok((self, &self.cached.as_ref().unwrap().1))
    }

    fn cache_prefix(&mut self, context: &str, longest: usize) {
        let tokens = self.model.prefix_tokens(context, longest);
        if !self.cached.as_ref().is_some_and(|(old, _)| *old == tokens) {
            let root = self.model.run_prefix(&tokens);
            self.cached = Some((tokens, root));
            self.prefixes = PrefixCache::default();
        }
    }

    /// Only a completed pass updates the cache. At capacity restart with its
    /// parent-first states rather than retaining children without their parents.
    pub fn retain_prefixes(&mut self, pass: PrefixCache) {
        let cache = &mut self.prefixes;
        let added: usize = pass
            .states
            .iter()
            .filter(|(key, _)| !cache.states.contains_key(*key))
            .map(|(_, state)| state.bytes())
            .sum();
        if cache.bytes + added <= CACHE_BYTES {
            cache.states.extend(pass.states);
            cache.bytes += added;
        } else {
            *cache = pass;
        }
    }

    /// Advance all distinct missing prefixes of a single depth. The text includes
    /// the new character; several dictionary paths may spell the same text.
    pub fn advance(
        &self,
        branches: &[(&Prefix, &str)],
        next: &mut PrefixCache,
        mut still_current: impl FnMut() -> bool,
    ) -> Option<Vec<Arc<Prefix>>> {
        let mut missing = Vec::new();
        let mut unique = Vec::new();
        let mut indices = Vec::with_capacity(branches.len());
        for &(parent, text) in branches {
            if let Some(i) = unique.iter().position(|&(key, _)| key == text) {
                indices.push(i);
                continue;
            }
            let hit = self.prefixes.states.get(text);
            if hit.is_none() {
                let ch = text.chars().next_back().unwrap();
                let token = self.model.index.get(&ch).copied().unwrap_or(UNK);
                missing.push((parent, token));
            }
            indices.push(unique.len());
            unique.push((text, hit));
        }
        let mut fresh = Vec::with_capacity(missing.len());
        for batch in missing.chunks(4) {
            if !still_current() {
                return None;
            }
            fresh.extend(self.model.advance(batch));
        }
        let mut fresh = fresh.into_iter();
        let states: Vec<_> = unique
            .into_iter()
            .map(|(text, hit)| {
                let state = hit
                    .cloned()
                    .unwrap_or_else(|| Arc::new(fresh.next().unwrap()));
                next.remember(text, &state);
                state
            })
            .collect();
        Some(
            indices
                .into_iter()
                .map(|i| Arc::clone(&states[i]))
                .collect(),
        )
    }

    /// Mean log probability. The last character only needs its parent's
    /// distribution, never its own forward pass.
    pub fn log_probabilities(
        &mut self,
        context: &str,
        candidates: &[&str],
        mut still_current: impl FnMut() -> bool,
    ) -> Option<Vec<f32>> {
        let longest = candidates
            .iter()
            .map(|text| text.chars().count())
            .max()
            .unwrap_or(0);
        self.cache_prefix(context, longest);
        let root = &self.cached.as_ref().unwrap().1;
        let limit = self.model.config.context - root.history.len();
        let mut active: Vec<_> = candidates
            .iter()
            .enumerate()
            .filter(|(_, text)| !text.is_empty())
            .map(|(i, &text)| (i, text.chars(), None::<Arc<Prefix>>))
            .collect();
        let mut next = PrefixCache::default();
        let mut scores = vec![f32::NEG_INFINITY; candidates.len()];
        for depth in 1..=limit {
            active.retain_mut(|(i, chars, state)| {
                let ch = chars.next().unwrap();
                if chars.as_str().is_empty() || depth == limit {
                    let parent = state.as_deref().unwrap_or(root);
                    let token = self.model.index.get(&ch).copied().unwrap_or(UNK);
                    scores[*i] =
                        (parent.score + parent.last_distribution[token as usize]) / depth as f32;
                    false
                } else {
                    true
                }
            });
            if active.is_empty() {
                break;
            }
            let branches: Vec<_> = active
                .iter()
                .map(|(i, chars, state)| {
                    let text = candidates[*i];
                    (
                        state.as_deref().unwrap_or(root),
                        &text[..text.len() - chars.as_str().len()],
                    )
                })
                .collect();
            let states = self.advance(&branches, &mut next, &mut still_current)?;
            for ((_, _, state), prefix) in active.iter_mut().zip(states) {
                *state = Some(prefix);
            }
        }
        if !still_current() {
            return None;
        }
        self.retain_prefixes(next);
        Some(scores)
    }
}

const LANES: usize = 8;

fn dot<T: Copy + Into<f32>>(a: &[f32], b: &[T]) -> f32 {
    let mut partial = [0.0f32; LANES];
    let left = a.chunks_exact(LANES);
    let right = b.chunks_exact(LANES);
    let (tail_left, tail_right) = (left.remainder(), right.remainder());
    for (x, y) in left.zip(right) {
        for lane in 0..LANES {
            partial[lane] += x[lane] * y[lane].into();
        }
    }
    let mut total = partial.iter().sum::<f32>();
    for (x, y) in tail_left.iter().zip(tail_right) {
        total += x * (*y).into();
    }
    total
}

/// `out[m][o] = dot(x[m], w[o]) + bias[o]`, with both operands laid out row-major so every dot
/// product runs over contiguous memory.
fn linear(x: &[f32], w: &Tensor, bias: &[f32], inputs: usize, outputs: usize) -> Vec<f32> {
    let rows = x.len() / inputs;
    let mut out = vec![0.0; rows * outputs];
    w.write_gemm(x, inputs, outputs, &mut out);
    for target in out.chunks_exact_mut(outputs) {
        for (slot, &term) in target.iter_mut().zip(bias) {
            *slot += term;
        }
    }
    out
}

// Keep the same eight-lane reduction for every batch size, including partial tiles.
fn quantized<const M: usize, const N: usize>(
    x: &[f32],
    values: &[i8],
    scales: &[f32],
    width: usize,
    outputs: usize,
    out: &mut [f32],
) -> usize {
    let inputs: [_; M] = std::array::from_fn(|i| &x[i * width..(i + 1) * width]);
    let mut row = 0;
    while row + N <= outputs {
        let weights: [_; N] = std::array::from_fn(|j| {
            let start = (row + j) * width;
            &values[start..start + width]
        });
        let mut sums = [[[0.0; LANES]; N]; M];
        for k in 0..width / LANES {
            let at = k * LANES;
            let left = inputs.map(|x| &x[at..at + LANES]);
            let right = weights.map(|w| &w[at..at + LANES]);
            for lane in 0..LANES {
                for j in 0..N {
                    let weight = f32::from(right[j][lane]);
                    for i in 0..M {
                        sums[i][j][lane] += left[i][lane] * weight;
                    }
                }
            }
        }
        let mut totals = sums.map(|row| row.map(|lanes| lanes.into_iter().sum::<f32>()));
        for k in width / LANES * LANES..width {
            for j in 0..N {
                let weight = f32::from(weights[j][k]);
                for i in 0..M {
                    totals[i][j] += inputs[i][k] * weight;
                }
            }
        }
        for i in 0..M {
            for j in 0..N {
                out[i * outputs + row + j] = totals[i][j] * scales[row + j];
            }
        }
        row += N;
    }
    for j in row..outputs {
        let weights = &values[j * width..(j + 1) * width];
        for i in 0..M {
            out[i * outputs + j] = dot(inputs[i], weights) * scales[j];
        }
    }
    M
}

fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], width: usize) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (source, target) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let mean = source.iter().sum::<f32>() / width as f32;
        let variance = source
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f32>()
            / width as f32;
        let inverse = 1.0 / (variance + 1e-5).sqrt();
        for (index, slot) in target.iter_mut().enumerate() {
            *slot = (source[index] - mean) * inverse * weight[index] + bias[index];
        }
    }
    out
}

/// The exact GELU, matching `torch.nn.functional.gelu` with its default settings. The tanh
/// approximation is a different function and the model was not trained with it.
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// Abramowitz and Stegun 7.1.26, whose error stays below 1.5e-7 across the range.
fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-x * x).exp())
}

#[cfg(test)]
mod tests {
    use super::{erf, gelu};

    #[test]
    fn stable_normalizer_matches_independent_f64_mass_and_shifts() {
        fn ulp32(value: f64) -> f64 {
            let exponent = ((value as f32).to_bits() >> 23) & 255;
            2.0_f64.powi(if exponent == 0 {
                -149
            } else {
                exponent as i32 - 127 - 23
            })
        }
        for size in [3, 257, 12417] {
            for family in 0..4 {
                let original: Vec<f32> = (0..size)
                    .map(|i| match family {
                        0 => 0.0,
                        1 => {
                            if i == 0 {
                                0.0
                            } else {
                                -16.0
                            }
                        }
                        2 => -((i % 257) as f32) / 8.0,
                        _ => {
                            if i == 0 {
                                0.0
                            } else {
                                [-2.0, -16.0, -80.0, -1000.0][(i - 1) % 4]
                            }
                        }
                    })
                    .collect();
                let mut base = original.clone();
                super::log_softmax_in_place(&mut base);
                for shift in [0.0, -1024.0, 32.0, 1024.0] {
                    let supplied: Vec<f32> = original.iter().map(|x| x + shift).collect();
                    assert!(supplied
                        .iter()
                        .zip(&original)
                        .all(|(&x, &y)| x - shift == y));
                    // Independent reference: exact supplied f32 logits, f64 subtraction AND exp.
                    let highest = supplied.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let log_sum = supplied
                        .iter()
                        .map(|&x| (f64::from(x) - highest).exp())
                        .sum::<f64>()
                        .ln();
                    let mut actual = supplied.clone();
                    super::log_softmax_in_place(&mut actual);
                    for ((&got, &input), &unshifted) in actual.iter().zip(&supplied).zip(&base) {
                        let reference = (f64::from(input) - highest) - log_sum;
                        assert!(got.is_finite());
                        assert!(
                            (f64::from(got) - reference).abs() <= 2.0 * ulp32(reference) + 2e-6
                        );
                        assert!((got - unshifted).abs() <= 2e-6);
                    }
                    let mass = actual.iter().map(|&x| f64::from(x).exp()).sum::<f64>();
                    assert!((mass - 1.0).abs() <= 5e-6);
                }
            }
        }
    }

    fn reranker() -> super::Reranker {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/models/sentence-model.safetensors");
        let model = super::SentenceModel::load(&std::fs::read(path).expect("model asset"))
            .expect("valid model");
        super::Reranker::new(std::sync::Arc::new(model))
    }

    #[test]
    fn independent_branches_keep_single_step_bits() {
        let mut scorer = reranker();
        let (prepared, root) = scorer.prefix("昨天", 6).unwrap();
        let model = prepared.model();
        assert!(model.next_log_probability(root, '\u{10ffff}').is_none());
        let token = |c| model.index[&c];
        let parents = model.advance(&[
            (root, token('我')),
            (root, token('今')),
            (root, token('天')),
        ]);
        // Different lengths and repeated parents expose accidental cross-branch attention.
        let branches = [
            (root, token('他')),
            (&parents[0], token('们')),
            (&parents[1], token('天')),
            (&parents[0], token('今')),
            (&parents[2], token('气')),
        ];
        let actual = model.advance(&branches);
        for ((prefix, token), actual) in branches.iter().zip(actual) {
            let expected = model.advance(&[(prefix, *token)]).remove(0);
            assert_eq!(actual.history.len(), prefix.history.len() + 1);
            assert_eq!(actual.history, expected.history);
            for (token, parent) in actual.history.iter().zip(&prefix.history) {
                assert!(std::sync::Arc::ptr_eq(token, parent));
            }
            assert_eq!(actual.last_distribution, expected.last_distribution);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits());
        }
        assert!(scorer.prefix("", scorer.model().context_length()).is_err());
    }

    #[test]
    fn batched_quantized_dots_match_single_rows() {
        let width = 192;
        let rows = 17;
        let mut values = vec![0i8; rows * width];
        let mut scales = vec![0.0; rows];
        let mut x = vec![0.0; width];
        for (index, value) in values.iter_mut().enumerate() {
            *value = (index * 17).wrapping_sub(40) as i8;
        }
        for (index, scale) in scales.iter_mut().enumerate() {
            *scale = 0.01 * (index as f32 + 1.0);
        }
        for (index, value) in x.iter_mut().enumerate() {
            *value = ((index % 9) as f32 - 4.0) * 0.125;
        }
        let mut out = vec![0.0; rows];
        super::quantized::<1, 8>(&x, &values, &scales, width, rows, &mut out);
        for row in 0..rows {
            let start = row * width;
            let alone = super::dot(&x, &values[start..start + width]) * scales[row];
            assert_eq!(out[row].to_bits(), alone.to_bits());
        }
        let width = 20;
        let rows = 9;
        let mut values = vec![0i8; rows * width];
        for (index, value) in values.iter_mut().enumerate() {
            *value = index.wrapping_sub(3) as i8;
        }
        let scales = vec![0.5; rows];
        let x: Vec<f32> = (0..width).map(|index| index as f32 * -0.25).collect();
        let mut out = vec![0.0; rows];
        super::quantized::<1, 8>(&x, &values, &scales, width, rows, &mut out);
        for row in 0..rows {
            let start = row * width;
            let alone = super::dot(&x, &values[start..start + width]) * scales[row];
            assert_eq!(out[row].to_bits(), alone.to_bits());
        }
    }

    #[test]
    fn matrix_batches_preserve_single_row_bits_and_bias() {
        for (width, outputs) in [
            (192_usize, 17_usize),
            (768, 9),
            (195, 7),
            (771, 5),
            (192, 9358),
            (448, 17),
        ] {
            let values: Vec<i8> = (0..width * outputs)
                .map(|index| (index * 17).wrapping_sub(40) as i8)
                .collect();
            let scales: Vec<f32> = (0..outputs)
                .map(|index| 0.0007 * (index as f32 + 1.0))
                .collect();
            let bias: Vec<f32> = (0..outputs)
                .map(|index| ((index * 53 % 101) as f32 - 50.0) / 29.0)
                .collect();
            for quantized in [true, false] {
                let matrix = if quantized {
                    super::Tensor::Quantized {
                        values: values.clone(),
                        scales: scales.clone(),
                    }
                } else {
                    super::Tensor::Float(
                        values
                            .iter()
                            .map(|&value| f32::from(value) / 37.0)
                            .collect(),
                    )
                };
                for batch in [0, 1, 2, 3, 4, 5, 6, 7, 12] {
                    let x: Vec<f32> = (0..batch * width)
                        .map(|index| ((index * 37 % 251) as f32 - 125.0) / 13.0)
                        .collect();
                    let mut expected = vec![0.0; batch * outputs];
                    for (source, target) in x
                        .chunks_exact(width)
                        .zip(expected.chunks_exact_mut(outputs))
                    {
                        for (i, slot) in target.iter_mut().enumerate() {
                            let span = i * width..(i + 1) * width;
                            *slot = match &matrix {
                                super::Tensor::Quantized { values, scales } => {
                                    super::dot(source, &values[span]) * scales[i]
                                }
                                super::Tensor::Float(values) => super::dot(source, &values[span]),
                            };
                        }
                    }
                    let mut actual = vec![0.0; expected.len()];
                    matrix.write_gemm(&x, width, outputs, &mut actual);
                    assert_eq!(
                        actual
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        "width={width}, outputs={outputs}, batch={batch}, quantized={quantized}"
                    );
                    for target in expected.chunks_exact_mut(outputs) {
                        for (slot, term) in target.iter_mut().zip(&bias) {
                            *slot += term;
                        }
                    }
                    let actual = super::linear(&x, &matrix, &bias, width, outputs);
                    assert_eq!(
                        actual.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                        expected.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                        "biased width={width}, outputs={outputs}, batch={batch}, quantized={quantized}"
                    );
                }
            }
        }
    }

    #[test]
    fn shared_prefixes_match_full_forwards_bit_for_bit() {
        let mut scorer = reranker();
        for context in ["昨天", "", "医生调整了药物的", &"昨天".repeat(40)] {
            for candidates in [
                &["我今天去上班", "我今天去上班了", "我今天去工作"][..],
                &["我今天去工作", "我今天去上班", "我们", "我今", "我们"],
                &["", "我", "今天", "我今天", "今天去工作", "剂"],
                &["我", "今"],
                &["我今天去上班", "今天", "我"],
            ] {
                let expected = scorer.model.score(context, candidates);
                let actual = scorer
                    .log_probabilities(context, candidates, || true)
                    .unwrap();
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
        assert_eq!(
            scorer.log_probabilities("", &[""], || true).unwrap(),
            vec![f32::NEG_INFINITY]
        );
        assert!(scorer.prefixes.states.is_empty());
    }

    #[test]
    fn search_and_ranking_reuse_only_advanced_states_under_a_matching_root() {
        use std::sync::Arc;
        let mut scorer = reranker();
        scorer
            .log_probabilities("昨天", &["我们", "我们来", "我们去"], || true)
            .unwrap();
        let known = scorer.prefixes.states["我们"].clone();
        assert!(!scorer.prefixes.states.contains_key("我们去"));
        let mut cache = super::PrefixCache::default();
        let (prepared, root) = scorer.prefix("昨天", 4).unwrap();
        let parents = prepared
            .advance(
                &[(root, "我"), (root, "你"), (root, "我")],
                &mut cache,
                || true,
            )
            .unwrap();
        assert!(Arc::ptr_eq(&parents[0], &parents[2]));
        let branches = prepared
            .advance(
                &[(&parents[0], "我们"), (&parents[1], "你们")],
                &mut cache,
                || true,
            )
            .unwrap();
        assert!(Arc::ptr_eq(&known, &branches[0]));
        scorer.retain_prefixes(cache);
        scorer
            .log_probabilities("昨天", &["我们去", "你们去"], || true)
            .unwrap();
        assert!(Arc::ptr_eq(&scorer.prefixes.states["你们"], &branches[1]));
        let retained = scorer.prefixes.states.len();
        scorer
            .log_probabilities("昨天", &["今天", "明天"], || true)
            .unwrap();
        assert_eq!(scorer.prefixes.states.len() - retained, 2);
        assert!(Arc::ptr_eq(&scorer.prefixes.states["你们"], &branches[1]));
        let bytes = scorer.prefixes.bytes;
        scorer
            .log_probabilities("昨天", &["今天", "你们去"], || true)
            .unwrap();
        assert_eq!(scorer.prefixes.bytes, bytes);
        scorer.prefix("今天", 4).unwrap();
        assert!(scorer.prefixes.states.is_empty());
        assert_eq!(scorer.prefixes.bytes, 0);

        let context = "昨天".repeat(40);
        scorer
            .log_probabilities(&context, &["今天去上班"], || true)
            .unwrap();
        scorer.prefix(&context, 3).unwrap();
        assert!(scorer.prefixes.states.is_empty());
        let candidates = ["我们去", "我们来"];
        assert_eq!(
            scorer
                .log_probabilities(&context, &candidates, || true)
                .unwrap(),
            scorer.model.score(&context, &candidates)
        );
    }

    #[test]
    fn interrupted_ranking_keeps_the_last_complete_pass() {
        let mut scorer = reranker();
        scorer
            .log_probabilities("昨天", &["我去"], || true)
            .unwrap();
        let previous = scorer.prefixes.states["我"].clone();
        let mut calls = 0;
        assert!(scorer
            .log_probabilities("昨天", &["今天"], || {
                calls += 1;
                calls == 1
            })
            .is_none());
        assert!(!scorer.prefixes.states.contains_key("今"));
        let candidates = ["今天", "明天", "每天", "全天", "阴天", "晴天"];
        let mut batches = 0;
        assert!(scorer
            .log_probabilities("昨天", &candidates, || {
                batches += 1;
                batches == 1
            })
            .is_none());
        assert_eq!(batches, 2);
        assert!(std::sync::Arc::ptr_eq(
            &previous,
            &scorer.prefixes.states["我"]
        ));
        assert_eq!(scorer.prefixes.states.len(), 1);
        assert_eq!(
            scorer
                .log_probabilities("昨天", &candidates, || true)
                .unwrap(),
            scorer.model.score("昨天", &candidates)
        );
    }

    #[test]
    fn erf_matches_known_values() {
        assert!((erf(0.0) - 0.0).abs() < 1e-6);
        assert!((erf(0.5) - 0.520_499_9).abs() < 1e-6);
        assert!((erf(1.0) - 0.842_700_8).abs() < 1e-6);
        assert!((erf(-1.0) + 0.842_700_8).abs() < 1e-6);
        assert!((erf(3.0) - 0.999_977_9).abs() < 1e-6);
    }

    #[test]
    fn gelu_matches_torch_reference() {
        // Values taken from torch.nn.functional.gelu with its default exact formulation.
        assert!((gelu(0.0) - 0.0).abs() < 1e-6);
        assert!((gelu(1.0) - 0.841_344_8).abs() < 1e-6);
        assert!((gelu(-1.0) + 0.158_655_25).abs() < 1e-6);
        assert!((gelu(2.0) - 1.954_499_7).abs() < 1e-6);
    }
}
