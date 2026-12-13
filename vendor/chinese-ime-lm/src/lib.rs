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

/// A weight matrix, kept in whatever precision the file stored it in.
///
/// Quantized matrices are not expanded on load. A per-output-row scale is a constant factor for the
/// whole row, so it lifts out of the dot product and multiplies the result once — identical
/// arithmetic, a quarter of the memory. The model runs inside an iOS keyboard extension, where
/// turning a 4.5 MB file into 24.5 MB resident is most of what the process is allowed.
struct Matrix {
    inner: Tensor,
}

impl Matrix {
    fn len(&self) -> usize {
        self.inner.len()
    }

    /// `out[row] = dot(x, row) * scale[row]`. Several quantized rows share one pass over `x` so
    /// their independent sums overlap; each row still uses the same eight-lane sum as `dot_i8`.
    fn write_gemv(&self, x: &[f32], width: usize, out: &mut [f32]) {
        match &self.inner {
            Tensor::Float(values) => {
                for (row, slot) in out.iter_mut().enumerate() {
                    let start = row * width;
                    *slot = dot(x, &values[start..start + width]);
                }
            }
            Tensor::Quantized { values, scales } => {
                quantized_gemv(x, values, scales, width, out);
            }
        }
    }

    fn write_gemm(&self, x: &[f32], width: usize, outputs: usize, out: &mut [f32]) {
        if let Tensor::Quantized { values, scales } = &self.inner {
            let batch = x.len() / width;
            let quads = batch / 4;
            for quad in 0..quads {
                let source = &x[quad * 4 * width..(quad + 1) * 4 * width];
                let target = &mut out[quad * 4 * outputs..(quad + 1) * 4 * outputs];
                let (first, rest) = target.split_at_mut(outputs);
                let (second, rest) = rest.split_at_mut(outputs);
                let (third, fourth) = rest.split_at_mut(outputs);
                quantized_gemv_quad(
                    [
                        &source[..width],
                        &source[width..2 * width],
                        &source[2 * width..3 * width],
                        &source[3 * width..],
                    ],
                    values,
                    scales,
                    width,
                    [first, second, third, fourth],
                );
            }
            let pairs = batch / 2;
            for pair in quads * 2..pairs {
                let source = &x[pair * 2 * width..(pair + 1) * 2 * width];
                let target = &mut out[pair * 2 * outputs..(pair + 1) * 2 * outputs];
                let (first, second) = target.split_at_mut(outputs);
                quantized_gemv_pair(
                    [&source[..width], &source[width..]],
                    values,
                    scales,
                    width,
                    [first, second],
                );
            }
            if batch % 2 != 0 {
                self.write_gemv(
                    &x[pairs * 2 * width..],
                    width,
                    &mut out[pairs * 2 * outputs..],
                );
            }
        } else {
            for (source, target) in x.chunks_exact(width).zip(out.chunks_exact_mut(outputs)) {
                self.write_gemv(source, width, target);
            }
        }
    }

    /// One row as `f32`, for the token table, which is read as an embedding as well as multiplied
    /// as an output projection. A row is `n_embd` values, so materializing it costs nothing.
    fn row(&self, index: usize, width: usize) -> Vec<f32> {
        let span = index * width..(index + 1) * width;
        match &self.inner {
            Tensor::Float(values) => values[span].to_vec(),
            Tensor::Quantized { values, scales } => {
                let scale = scales[index];
                values[span].iter().map(|&v| f32::from(v) * scale).collect()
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
    qkv_weight: Matrix,
    qkv_bias: Vec<f32>,
    proj_weight: Matrix,
    proj_bias: Vec<f32>,
    ln2_weight: Vec<f32>,
    ln2_bias: Vec<f32>,
    fc_weight: Matrix,
    fc_bias: Vec<f32>,
    out_weight: Matrix,
    out_bias: Vec<f32>,
}

pub struct SentenceModel {
    config: Config,
    index: HashMap<char, u32>,
    token: Matrix,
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
                qkv_weight: Matrix {
                    inner: weights.take_tensor(&name("qkv.weight"))?,
                },
                qkv_bias: weights.take(&name("qkv.bias"))?,
                proj_weight: Matrix {
                    inner: weights.take_tensor(&name("proj.weight"))?,
                },
                proj_bias: weights.take(&name("proj.bias"))?,
                ln2_weight: weights.take(&name("ln2.weight"))?,
                ln2_bias: weights.take(&name("ln2.bias"))?,
                fc_weight: Matrix {
                    inner: weights.take_tensor(&name("fc.weight"))?,
                },
                fc_bias: weights.take(&name("fc.bias"))?,
                out_weight: Matrix {
                    inner: weights.take_tensor(&name("out.weight"))?,
                },
                out_bias: weights.take(&name("out.bias"))?,
            });
        }

        let model = Self {
            config,
            index,
            token: Matrix {
                inner: weights.take_tensor("tok.weight")?,
            },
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
            x.extend(self.embed(&[token], offset));
            let mut history = Vec::with_capacity(offset + 1);
            history.extend_from_slice(&prefix.history);
            history.push(self.empty_token());
            advanced.push(Prefix {
                history,
                last_distribution: Vec::new(),
                score: prefix.score + prefix.last_distribution[token as usize],
            });
        }
        let mut scores = Vec::new();
        for (layer, block) in self.blocks.iter().enumerate() {
            let normed = layer_norm(&x, &block.ln1_weight, &block.ln1_bias, n_embd);
            let qkv = linear(
                &normed,
                &block.qkv_weight,
                &block.qkv_bias,
                n_embd,
                3 * n_embd,
            );
            let mut attended = vec![0.0; x.len()];
            for ((prefix, row), out) in advanced
                .iter_mut()
                .zip(qkv.chunks_exact(3 * n_embd))
                .zip(attended.chunks_exact_mut(n_embd))
            {
                self.attention(row, layer, &mut prefix.history, &mut scores, out);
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
            self.feed_forward(&mut x, block);
        }
        let normed = layer_norm(&x, &self.final_weight, &self.final_bias, n_embd);
        let mut logits = vec![0.0; branches.len() * self.config.vocab];
        self.token
            .write_gemm(&normed, n_embd, self.config.vocab, &mut logits);
        for (prefix, distribution) in advanced
            .iter_mut()
            .zip(logits.chunks_exact_mut(self.config.vocab))
        {
            log_softmax_in_place(distribution);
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

    fn embed(&self, tokens: &[u32], offset: usize) -> Vec<f32> {
        let n_embd = self.config.n_embd;
        let mut x = vec![0.0; tokens.len() * n_embd];
        for (step, &token) in tokens.iter().enumerate() {
            let token = (token as usize).min(self.config.vocab - 1);
            let position = (offset + step).min(self.config.context - 1);
            let row = &mut x[step * n_embd..(step + 1) * n_embd];
            let token_row = self.token.row(token, n_embd);
            let position_row = &self.position[position * n_embd..(position + 1) * n_embd];
            for ((out, &t), &p) in row.iter_mut().zip(&token_row).zip(position_row) {
                *out = t + p;
            }
        }
        x
    }

    /// Runs the prefix and keeps every layer's keys and values.
    fn run_prefix(&self, tokens: &[u32]) -> Prefix {
        let n_embd = self.config.n_embd;
        let mut x = self.embed(tokens, 0);
        let mut history: Vec<_> = tokens.iter().map(|_| self.empty_token()).collect();
        let mut scores = Vec::new();
        for (layer, block) in self.blocks.iter().enumerate() {
            let normed = layer_norm(&x, &block.ln1_weight, &block.ln1_bias, n_embd);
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
                self.attention(row, layer, &mut history[..=step], &mut scores, out);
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
            self.feed_forward(&mut x, block);
        }
        let last = (tokens.len() - 1) * n_embd;
        let last_hidden = layer_norm(&x[last..], &self.final_weight, &self.final_bias, n_embd);
        let last_distribution = self.distribution(&last_hidden);
        Prefix {
            history,
            last_distribution,
            score: 0.0,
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

    /// log P over the whole vocabulary for the state at `hidden`.
    fn distribution(&self, hidden: &[f32]) -> Vec<f32> {
        let n_embd = self.config.n_embd;
        let mut logits = vec![0.0; self.config.vocab];
        self.token.write_gemv(hidden, n_embd, &mut logits);
        log_softmax_in_place(&mut logits);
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
/// One completed beam or ranking pass. Long contexts and large models hold fewer
/// states; the active frontier is independent of this reuse budget.
#[derive(Default)]
pub struct PrefixCache {
    states: HashMap<String, Arc<Prefix>>,
    bytes: usize,
}

impl PrefixCache {
    fn remember(&mut self, text: &str, state: &Arc<Prefix>) {
        // Each pass visits parents first, so only the final KV row is new.
        let bytes = (state.last_distribution.len() + state.history.last().unwrap().len())
            * std::mem::size_of::<f32>()
            + std::mem::size_of_val(&state.history[..]);
        if self.bytes + bytes <= 8 * 1024 * 1024 {
            self.states.insert(text.into(), Arc::clone(state));
            self.bytes += bytes;
        }
    }
}

pub struct Reranker {
    model: Arc<SentenceModel>,
    cached: Option<(Vec<u32>, Prefix)>,
    search: PrefixCache,
    ranked: PrefixCache,
}

impl Reranker {
    pub fn new(model: Arc<SentenceModel>) -> Self {
        Self {
            model,
            cached: None,
            search: PrefixCache::default(),
            ranked: PrefixCache::default(),
        }
    }

    pub fn model(&self) -> &SentenceModel {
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
            self.search = PrefixCache::default();
            self.ranked = PrefixCache::default();
        }
    }

    pub fn retain_search_prefixes(&mut self, search: PrefixCache) {
        self.search = search;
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
            let hit = self
                .search
                .states
                .get(text)
                .or_else(|| self.ranked.states.get(text));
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
            .map(|(i, &text)| (i, text.char_indices(), None::<Arc<Prefix>>))
            .collect();
        let mut next = PrefixCache::default();
        let mut scores = vec![f32::NEG_INFINITY; candidates.len()];
        for depth in 1..=limit {
            let mut texts = Vec::with_capacity(active.len());
            active.retain_mut(|(i, chars, state)| {
                let (start, ch) = chars.next().unwrap();
                if chars.as_str().is_empty() || depth == limit {
                    let parent = state.as_deref().unwrap_or(root);
                    let token = self.model.index.get(&ch).copied().unwrap_or(UNK);
                    scores[*i] =
                        (parent.score + parent.last_distribution[token as usize]) / depth as f32;
                    false
                } else {
                    texts.push(&candidates[*i][..start + ch.len_utf8()]);
                    true
                }
            });
            if active.is_empty() {
                break;
            }
            let branches: Vec<_> = active
                .iter()
                .zip(texts)
                .map(|((_, _, state), text)| (state.as_deref().unwrap_or(root), text))
                .collect();
            let states = self.advance(&branches, &mut next, &mut still_current)?;
            for ((_, _, state), prefix) in active.iter_mut().zip(states) {
                *state = Some(prefix);
            }
        }
        self.ranked = next;
        Some(scores)
    }
}

/// Independent accumulators rather than one running sum.
///
/// A single accumulator makes every multiply-add wait for the previous one, so the loop runs at the
/// latency of the fused multiply-add instead of its throughput and leaves most of the core idle.
/// Eight partial sums give the pipeline eight independent chains to interleave. The summation order
/// differs from a serial reduction, which is immaterial here: the result feeds a ranking, and the
/// order was never guaranteed to match the trainer's anyway.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 8;
    let mut partial = [0.0f32; LANES];
    let left = a.chunks_exact(LANES);
    let right = b.chunks_exact(LANES);
    let (tail_left, tail_right) = (left.remainder(), right.remainder());
    for (x, y) in left.zip(right) {
        for lane in 0..LANES {
            partial[lane] += x[lane] * y[lane];
        }
    }
    let mut total = partial.iter().sum::<f32>();
    for (x, y) in tail_left.iter().zip(tail_right) {
        total += x * y;
    }
    total
}

/// `out[m][o] = dot(x[m], w[o]) + bias[o]`, with both operands laid out row-major so every dot
/// product runs over contiguous memory.
fn linear(x: &[f32], w: &Matrix, bias: &[f32], inputs: usize, outputs: usize) -> Vec<f32> {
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

/// Eight independent output rows. Each row keeps the eight-lane sum of `dot_i8`; the rows do not
/// share accumulators, so a row's bits match scoring it alone.
fn dot8(x: &[f32], rows: [&[i8]; 8]) -> [f32; 8] {
    const LANES: usize = 8;
    let mut p0 = [0.0f32; LANES];
    let mut p1 = [0.0f32; LANES];
    let mut p2 = [0.0f32; LANES];
    let mut p3 = [0.0f32; LANES];
    let mut p4 = [0.0f32; LANES];
    let mut p5 = [0.0f32; LANES];
    let mut p6 = [0.0f32; LANES];
    let mut p7 = [0.0f32; LANES];
    let n = x.len() / LANES;
    for chunk in 0..n {
        let at = chunk * LANES;
        let x = &x[at..at + LANES];
        let y0 = &rows[0][at..at + LANES];
        let y1 = &rows[1][at..at + LANES];
        let y2 = &rows[2][at..at + LANES];
        let y3 = &rows[3][at..at + LANES];
        let y4 = &rows[4][at..at + LANES];
        let y5 = &rows[5][at..at + LANES];
        let y6 = &rows[6][at..at + LANES];
        let y7 = &rows[7][at..at + LANES];
        for lane in 0..LANES {
            p0[lane] += x[lane] * f32::from(y0[lane]);
            p1[lane] += x[lane] * f32::from(y1[lane]);
            p2[lane] += x[lane] * f32::from(y2[lane]);
            p3[lane] += x[lane] * f32::from(y3[lane]);
            p4[lane] += x[lane] * f32::from(y4[lane]);
            p5[lane] += x[lane] * f32::from(y5[lane]);
            p6[lane] += x[lane] * f32::from(y6[lane]);
            p7[lane] += x[lane] * f32::from(y7[lane]);
        }
    }
    let mut totals = [
        sum_lanes(p0),
        sum_lanes(p1),
        sum_lanes(p2),
        sum_lanes(p3),
        sum_lanes(p4),
        sum_lanes(p5),
        sum_lanes(p6),
        sum_lanes(p7),
    ];
    for index in n * LANES..x.len() {
        totals[0] += x[index] * f32::from(rows[0][index]);
        totals[1] += x[index] * f32::from(rows[1][index]);
        totals[2] += x[index] * f32::from(rows[2][index]);
        totals[3] += x[index] * f32::from(rows[3][index]);
        totals[4] += x[index] * f32::from(rows[4][index]);
        totals[5] += x[index] * f32::from(rows[5][index]);
        totals[6] += x[index] * f32::from(rows[6][index]);
        totals[7] += x[index] * f32::from(rows[7][index]);
    }
    totals
}

fn sum_lanes(lanes: [f32; 8]) -> f32 {
    let mut total = 0.0;
    for lane in lanes {
        total += lane;
    }
    total
}

fn quantized_gemv(x: &[f32], values: &[i8], scales: &[f32], width: usize, out: &mut [f32]) {
    let rows = out.len();
    let mut row = 0;
    while row + 8 <= rows {
        let at = |offset: usize| &values[(row + offset) * width..(row + offset + 1) * width];
        let dots = dot8(x, [at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7)]);
        for offset in 0..8 {
            out[row + offset] = dots[offset] * scales[row + offset];
        }
        row += 8;
    }
    while row < rows {
        let start = row * width;
        out[row] = dot_i8(x, &values[start..start + width]) * scales[row];
        row += 1;
    }
}

// Two input rows share each weight conversion without changing either dot product's reduction.
fn dot2x4(x: [&[f32]; 2], rows: [&[i8]; 4]) -> [[f32; 4]; 2] {
    const LANES: usize = 8;
    let mut p00 = [0.0f32; LANES];
    let mut p01 = [0.0f32; LANES];
    let mut p02 = [0.0f32; LANES];
    let mut p03 = [0.0f32; LANES];
    let mut p10 = [0.0f32; LANES];
    let mut p11 = [0.0f32; LANES];
    let mut p12 = [0.0f32; LANES];
    let mut p13 = [0.0f32; LANES];
    let n = x[0].len() / LANES;
    for chunk in 0..n {
        let at = chunk * LANES;
        let x0 = &x[0][at..at + LANES];
        let x1 = &x[1][at..at + LANES];
        let y0 = &rows[0][at..at + LANES];
        let y1 = &rows[1][at..at + LANES];
        let y2 = &rows[2][at..at + LANES];
        let y3 = &rows[3][at..at + LANES];
        for lane in 0..LANES {
            let y0 = f32::from(y0[lane]);
            let y1 = f32::from(y1[lane]);
            let y2 = f32::from(y2[lane]);
            let y3 = f32::from(y3[lane]);
            p00[lane] += x0[lane] * y0;
            p01[lane] += x0[lane] * y1;
            p02[lane] += x0[lane] * y2;
            p03[lane] += x0[lane] * y3;
            p10[lane] += x1[lane] * y0;
            p11[lane] += x1[lane] * y1;
            p12[lane] += x1[lane] * y2;
            p13[lane] += x1[lane] * y3;
        }
    }
    let mut totals = [
        [
            sum_lanes(p00),
            sum_lanes(p01),
            sum_lanes(p02),
            sum_lanes(p03),
        ],
        [
            sum_lanes(p10),
            sum_lanes(p11),
            sum_lanes(p12),
            sum_lanes(p13),
        ],
    ];
    for index in n * LANES..x[0].len() {
        for (row, weight) in rows.iter().enumerate() {
            let weight = f32::from(weight[index]);
            totals[0][row] += x[0][index] * weight;
            totals[1][row] += x[1][index] * weight;
        }
    }
    totals
}

fn quantized_gemv_pair(
    x: [&[f32]; 2],
    values: &[i8],
    scales: &[f32],
    width: usize,
    out: [&mut [f32]; 2],
) {
    let [first, second] = out;
    let rows = first.len();
    let mut row = 0;
    while row + 4 <= rows {
        let at = |offset: usize| &values[(row + offset) * width..(row + offset + 1) * width];
        let dots = dot2x4(x, [at(0), at(1), at(2), at(3)]);
        for offset in 0..4 {
            first[row + offset] = dots[0][offset] * scales[row + offset];
            second[row + offset] = dots[1][offset] * scales[row + offset];
        }
        row += 4;
    }
    while row < rows {
        let start = row * width;
        let weights = &values[start..start + width];
        first[row] = dot_i8(x[0], weights) * scales[row];
        second[row] = dot_i8(x[1], weights) * scales[row];
        row += 1;
    }
}

// Four inputs share two output rows, keeping eight independent vector accumulators.
fn dot4x2(x: [&[f32]; 4], rows: [&[i8]; 2]) -> [[f32; 2]; 4] {
    const LANES: usize = 8;
    let mut p00 = [0.0f32; LANES];
    let mut p01 = [0.0f32; LANES];
    let mut p10 = [0.0f32; LANES];
    let mut p11 = [0.0f32; LANES];
    let mut p20 = [0.0f32; LANES];
    let mut p21 = [0.0f32; LANES];
    let mut p30 = [0.0f32; LANES];
    let mut p31 = [0.0f32; LANES];
    let n = x[0].len() / LANES;
    for chunk in 0..n {
        let at = chunk * LANES;
        let x0 = &x[0][at..at + LANES];
        let x1 = &x[1][at..at + LANES];
        let x2 = &x[2][at..at + LANES];
        let x3 = &x[3][at..at + LANES];
        let y0 = &rows[0][at..at + LANES];
        let y1 = &rows[1][at..at + LANES];
        for lane in 0..LANES {
            let y0 = f32::from(y0[lane]);
            let y1 = f32::from(y1[lane]);
            p00[lane] += x0[lane] * y0;
            p01[lane] += x0[lane] * y1;
            p10[lane] += x1[lane] * y0;
            p11[lane] += x1[lane] * y1;
            p20[lane] += x2[lane] * y0;
            p21[lane] += x2[lane] * y1;
            p30[lane] += x3[lane] * y0;
            p31[lane] += x3[lane] * y1;
        }
    }
    let mut totals = [
        [sum_lanes(p00), sum_lanes(p01)],
        [sum_lanes(p10), sum_lanes(p11)],
        [sum_lanes(p20), sum_lanes(p21)],
        [sum_lanes(p30), sum_lanes(p31)],
    ];
    for index in n * LANES..x[0].len() {
        for (row, weight) in rows.iter().enumerate() {
            let weight = f32::from(weight[index]);
            for source in 0..4 {
                totals[source][row] += x[source][index] * weight;
            }
        }
    }
    totals
}

fn quantized_gemv_quad(
    x: [&[f32]; 4],
    values: &[i8],
    scales: &[f32],
    width: usize,
    out: [&mut [f32]; 4],
) {
    let [first, second, third, fourth] = out;
    let rows = first.len();
    let mut row = 0;
    while row + 2 <= rows {
        let at = |offset: usize| &values[(row + offset) * width..(row + offset + 1) * width];
        let dots = dot4x2(x, [at(0), at(1)]);
        for offset in 0..2 {
            first[row + offset] = dots[0][offset] * scales[row + offset];
            second[row + offset] = dots[1][offset] * scales[row + offset];
            third[row + offset] = dots[2][offset] * scales[row + offset];
            fourth[row + offset] = dots[3][offset] * scales[row + offset];
        }
        row += 2;
    }
    if row < rows {
        let weights = &values[row * width..(row + 1) * width];
        first[row] = dot_i8(x[0], weights) * scales[row];
        second[row] = dot_i8(x[1], weights) * scales[row];
        third[row] = dot_i8(x[2], weights) * scales[row];
        fourth[row] = dot_i8(x[3], weights) * scales[row];
    }
}

/// The quantized counterpart of `dot`, with the same eight independent accumulators and the same
/// reason for them. The row's scale is applied by the caller, once, rather than to every value:
/// that is the whole point of keeping the weights as `i8`.
fn dot_i8(a: &[f32], b: &[i8]) -> f32 {
    const LANES: usize = 8;
    let mut partial = [0.0f32; LANES];
    let left = a.chunks_exact(LANES);
    let right = b.chunks_exact(LANES);
    let (tail_left, tail_right) = (left.remainder(), right.remainder());
    for (x, y) in left.zip(right) {
        for lane in 0..LANES {
            partial[lane] += x[lane] * f32::from(y[lane]);
        }
    }
    let mut total = partial.iter().sum::<f32>();
    for (x, y) in tail_left.iter().zip(tail_right) {
        total += x * f32::from(*y);
    }
    total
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
        super::quantized_gemv(&x, &values, &scales, width, &mut out);
        for row in 0..rows {
            let start = row * width;
            let alone = super::dot_i8(&x, &values[start..start + width]) * scales[row];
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
        super::quantized_gemv(&x, &values, &scales, width, &mut out);
        for row in 0..rows {
            let start = row * width;
            let alone = super::dot_i8(&x, &values[start..start + width]) * scales[row];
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
                let inner = if quantized {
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
                let matrix = super::Matrix { inner };
                for batch in [0, 1, 2, 3, 4, 5, 6, 7, 12] {
                    let x: Vec<f32> = (0..batch * width)
                        .map(|index| ((index * 37 % 251) as f32 - 125.0) / 13.0)
                        .collect();
                    let mut expected = vec![0.0; batch * outputs];
                    for (source, target) in x
                        .chunks_exact(width)
                        .zip(expected.chunks_exact_mut(outputs))
                    {
                        matrix.write_gemv(source, width, target);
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
        assert!(scorer.ranked.states.is_empty());
    }

    #[test]
    fn search_and_ranking_reuse_only_advanced_states_under_a_matching_root() {
        use std::sync::Arc;
        let mut scorer = reranker();
        scorer
            .log_probabilities("昨天", &["我们", "我们来", "我们去"], || true)
            .unwrap();
        let known = scorer.ranked.states["我们"].clone();
        assert!(!scorer.ranked.states.contains_key("我们去"));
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
        scorer.retain_search_prefixes(cache);
        scorer
            .log_probabilities("昨天", &["我们去", "你们去"], || true)
            .unwrap();
        assert!(Arc::ptr_eq(&scorer.ranked.states["你们"], &branches[1]));
        scorer
            .log_probabilities("昨天", &["今天", "明天"], || true)
            .unwrap();
        assert_eq!(scorer.ranked.states.len(), 2);
        assert!(scorer.search.states.contains_key("你们"));
        scorer.prefix("今天", 4).unwrap();
        assert!(scorer.search.states.is_empty());
        assert!(scorer.ranked.states.is_empty());

        let context = "昨天".repeat(40);
        scorer
            .log_probabilities(&context, &["今天去上班"], || true)
            .unwrap();
        scorer.prefix(&context, 3).unwrap();
        assert!(scorer.ranked.states.is_empty());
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
        let previous = scorer.ranked.states["我"].clone();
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
            &scorer.ranked.states["我"]
        ));
        assert_eq!(scorer.ranked.states.len(), 1);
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
