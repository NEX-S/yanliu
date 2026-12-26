use crate::{
    Candidate, CandidateSource, Decoder,
    decoder::{DecodeCache, MAX_INPUT_BYTES, is_input_byte},
    learning::Learning,
    model::Promotion,
};
use std::sync::Arc;

/// Everything a background ranker needs; `revision` rejects a result for changed input.
pub struct SessionSnapshot {
    pub revision: u64,
    pub input: String,
    pub context: String,
    pub candidates: Vec<Candidate>,
    pub learning: Option<Arc<Learning>>,
}

impl SessionSnapshot {
    pub(crate) fn include_candidates(&mut self, additional: &[Candidate]) -> Vec<usize> {
        let mut changed = false;
        for candidate in additional {
            let matching = |existing: &Candidate| {
                existing.text == candidate.text && existing.consumed == candidate.consumed
            };
            if self
                .candidates
                .iter()
                .any(|existing| matching(existing) && existing.is_complete_conversion(&self.input))
            {
                continue;
            }
            // A proven verbatim path supersedes an incomplete or corrected reading.
            self.candidates.retain(|existing| !matching(existing));
            self.candidates.push(candidate.clone());
            changed = true;
        }
        if changed {
            self.candidates = rank_candidates(
                &self.input,
                self.learning.as_deref(),
                std::mem::take(&mut self.candidates),
            );
        }
        additional
            .iter()
            .map(|candidate| {
                self.candidates
                    .iter()
                    .position(|existing| {
                        existing.text == candidate.text && existing.consumed == candidate.consumed
                    })
                    .expect("included candidate is present")
            })
            .collect()
    }
}

pub struct Session {
    decoder: Arc<Decoder>,
    decode_cache: DecodeCache,
    learning: Option<Arc<Learning>>,
    input: String,
    cursor: usize,
    revision: u64,
    candidates: Vec<Candidate>,
    browsed: bool,
    context: String,
    pending_selection: Option<(String, String)>,
    feedback: Option<Vec<(usize, f32)>>,
}

impl Session {
    /// Without `learning`, choices are neither recorded nor applied.
    pub fn new(decoder: Arc<Decoder>, learning: Option<Arc<Learning>>) -> Self {
        Self {
            decoder,
            decode_cache: DecodeCache::default(),
            learning,
            input: String::new(),
            cursor: 0,
            revision: 0,
            candidates: Vec::new(),
            browsed: false,
            context: String::new(),
            pending_selection: None,
            feedback: None,
        }
    }
    pub fn input(&self) -> &str {
        &self.input
    }
    pub fn cursor(&self) -> usize {
        self.cursor
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }
    pub fn browse(&mut self) {
        if !self.browsed {
            self.decoder.browse(&self.input, &mut self.candidates);
            self.browsed = true;
            self.revision += 1;
        }
    }
    pub fn context(&self) -> &str {
        &self.context
    }
    pub fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            revision: self.revision,
            input: self.input.clone(),
            context: self.context.clone(),
            candidates: self.candidates.clone(),
            learning: self.learning.clone(),
        }
    }
    /// Insert at the cursor; invalid text leaves the session unchanged.
    pub fn insert(&mut self, text: &str) -> Result<(), String> {
        if !text.bytes().all(is_input_byte) {
            return Err("input accepts ASCII letters and apostrophes".into());
        }
        if self.input.len() + text.len() > MAX_INPUT_BYTES {
            return Err(format!("input exceeds {MAX_INPUT_BYTES} bytes"));
        }
        if !text.is_empty() {
            self.pending_selection = None;
            self.input.insert_str(self.cursor, text);
            self.cursor += text.len();
            self.refresh();
        }
        Ok(())
    }
    pub fn backspace(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        self.delete_forward()
    }
    pub fn delete_forward(&mut self) -> bool {
        if self.cursor == self.input.len() {
            return false;
        }
        self.pending_selection = None;
        self.input.remove(self.cursor);
        self.refresh();
        true
    }
    pub fn move_cursor(&mut self, delta: isize) {
        self.cursor = self
            .cursor
            .saturating_add_signed(delta)
            .min(self.input.len());
    }
    /// Commit a candidate, keeping the raw input it did not consume.
    pub fn select(&mut self, index: usize) -> Option<String> {
        let candidate = self.candidates.get(index)?;
        if let Some(learning) = &self.learning {
            let complete = candidate.consumed == self.input.len();
            let completion = candidate.source == CandidateSource::Completion;
            let joined = self
                .pending_selection
                .as_ref()
                .filter(|_| complete && !completion)
                .map(|(raw, prefix)| (raw.as_str(), format!("{prefix}{}", candidate.text)));
            if !learning.record_choice(
                &self.input,
                &self.context,
                &self.candidates,
                index,
                joined.as_ref().map(|(raw, text)| (*raw, text.as_str())),
                self.feedback.as_deref(),
            ) {
                return None;
            }
            if complete || completion {
                self.pending_selection = None;
            } else {
                // Any edit breaks the chain, so the first input remains the full spelling.
                let (_, prefix) = self
                    .pending_selection
                    .get_or_insert_with(|| (self.input.clone(), String::new()));
                prefix.push_str(&candidate.text);
            }
        }
        self.input.drain(..candidate.consumed);
        self.cursor = self.cursor.saturating_sub(candidate.consumed);
        let text = std::mem::take(&mut self.candidates[index].text);
        self.append_context(&text);
        Some(text)
    }
    pub fn commit_raw(&mut self) -> Option<String> {
        self.pending_selection = None;
        if self.input.is_empty() {
            return None;
        }
        let text = std::mem::take(&mut self.input);
        self.cursor = 0;
        self.append_context(&text);
        Some(text)
    }
    pub fn reset(&mut self) {
        self.context.clear();
        self.cancel_input();
    }
    pub(crate) fn cancel_input(&mut self) {
        self.pending_selection = None;
        self.input.clear();
        self.cursor = 0;
        self.refresh();
    }
    pub fn set_context(&mut self, context: &str) -> bool {
        let context = &context[context_start(context)..];
        if self.context != context {
            self.pending_selection = None;
            context.clone_into(&mut self.context);
            self.refresh();
            true
        } else {
            false
        }
    }
    /// Return whether the menu changed, or `None` if the result is stale.
    pub fn apply_candidates(
        &mut self,
        revision: u64,
        mut candidates: Vec<Candidate>,
        promotion: &Promotion,
    ) -> Option<bool> {
        if revision != self.revision {
            return None;
        }
        let contextual = self.learning.as_ref().is_some_and(|l| l.contextual());
        self.feedback = promotion.apply(&self.input, &mut candidates, contextual);
        let changed = self.candidates != candidates;
        self.candidates = candidates;
        Some(changed)
    }
    pub(crate) fn append_context(&mut self, text: &str) {
        self.context.push_str(text);
        self.context.drain(..context_start(&self.context));
        self.refresh();
    }
    fn refresh(&mut self) {
        self.browsed = false;
        self.feedback = None;
        self.revision += 1;
        let Some(mut candidates) = self
            .decoder
            .decode_cached(&self.input, &mut self.decode_cache)
        else {
            self.candidates.clear();
            return;
        };
        if let Some(learning) = &self.learning {
            candidates.extend(learning.recall(&self.input, &candidates));
        }
        self.candidates = rank_candidates(&self.input, self.learning.as_deref(), candidates);
    }
}

fn context_start(text: &str) -> usize {
    text.char_indices().rev().nth(63).map_or(0, |(i, _)| i)
}

fn rank_candidates(
    input: &str,
    learning: Option<&Learning>,
    mut candidates: Vec<Candidate>,
) -> Vec<Candidate> {
    let compare = |a: &Candidate, b: &Candidate, ac: u32, bc: u32| {
        b.rank_class(input)
            .cmp(&a.rank_class(input))
            .then(b.consumed.cmp(&a.consumed))
            .then(bc.cmp(&ac))
            .then(b.score.total_cmp(&a.score))
    };
    let Some(learning) = learning else {
        candidates.sort_by(|a, b| compare(a, b, 0, 0));
        return candidates;
    };
    let counts = learning.counts(input, &candidates);
    let mut ranked: Vec<_> = candidates.into_iter().zip(counts).collect();
    for (candidate, count) in &mut ranked {
        if *count > 0 {
            candidate.source = CandidateSource::User;
        }
    }
    ranked.sort_by(|(a, ac), (b, bc)| compare(a, b, *ac, *bc));
    ranked.into_iter().map(|(candidate, _)| candidate).collect()
}

#[cfg(test)]
mod cache_tests;

#[cfg(test)]
mod transposition_tests;

#[cfg(test)]
mod neighbor_tests;

#[cfg(test)]
mod missing_letter_tests;

#[cfg(test)]
mod explicit_boundary_tests;
