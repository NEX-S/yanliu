//! Bounded pinyin recall and language-model candidate ordering.
use crate::{
    Candidate, CandidateSource, Decoder, decoder::single_initial, session::SessionSnapshot,
};
use chinese_ime_lm::{Reranker, SentenceModel};
use serde::Serialize;
use std::{error::Error, path::Path, sync::Arc};

#[cfg(feature = "accelerator")]
mod openvino;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub struct Model {
    backend: Backend,
}

#[derive(Serialize, PartialEq)]
pub struct CandidateScore {
    pub index: usize,
    pub language: f32,
    pub dictionary: f32,
    pub recency: f32,
    pub personal: f32,
    pub count: u32,
    pub frequency: f32,
    pub total: f32,
}

#[derive(Serialize, PartialEq)]
pub struct Promotion {
    pub prior_scale: f32,
    pub margin: f32,
    pub index: Option<usize>,
    /// Original scoring-menu indices in descending total-score order.
    pub order: Vec<usize>,
    pub scores: Vec<CandidateScore>,
    #[serde(skip)]
    pub(crate) feedback: bool,
}

enum Backend {
    Cpu(Reranker),
    #[cfg(feature = "accelerator")]
    Accelerator(openvino::Ranker),
}

impl Backend {
    fn recall(
        &mut self,
        decoder: &Decoder,
        input: &str,
        context: &str,
        still_current: impl FnMut() -> bool,
    ) -> Result<Option<Vec<Candidate>>> {
        match self {
            Self::Cpu(reranker) => {
                Ok(decoder.neural_candidates(input, context, reranker, still_current)?)
            }
            #[cfg(feature = "accelerator")]
            Self::Accelerator(ranker) => ranker.recall(decoder, input, context, still_current),
        }
    }

    fn context_length(&self) -> usize {
        match self {
            Self::Cpu(reranker) => reranker.model().context_length(),
            #[cfg(feature = "accelerator")]
            Self::Accelerator(_) => openvino::CONTEXT,
        }
    }

    fn contains_character(&self, character: char) -> bool {
        match self {
            Self::Cpu(reranker) => reranker.model().contains_character(character),
            #[cfg(feature = "accelerator")]
            Self::Accelerator(ranker) => ranker.contains_character(character),
        }
    }

    fn log_probabilities(
        &mut self,
        context: &str,
        candidates: &[&str],
        still_current: impl FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>> {
        match self {
            Self::Cpu(reranker) => {
                Ok(reranker.log_probabilities(context, candidates, still_current))
            }
            #[cfg(feature = "accelerator")]
            Self::Accelerator(ranker) => {
                ranker.log_probabilities(context, candidates, still_current)
            }
        }
    }
}

impl Model {
    /// `device` is `cpu`, or `gpu`/`npu` with the OpenVINO runtime directory of an accelerator build.
    pub fn load(path: &Path, device: &str, runtime_dir: Option<&Path>) -> Result<Self> {
        let backend = match (device, runtime_dir) {
            ("cpu", None) => {
                let context =
                    |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
                let bytes = std::fs::read(path).map_err(|error| context(&error))?;
                let model = SentenceModel::load(&bytes).map_err(|error| context(&error))?;
                Backend::Cpu(Reranker::new(Arc::new(model)))
            }
            ("cpu", Some(_)) | (_, None) => {
                return Err("gpu/npu need an OpenVINO runtime directory; cpu takes none".into());
            }
            #[cfg(feature = "accelerator")]
            (device, Some(runtime_dir)) => {
                Backend::Accelerator(openvino::Ranker::load(path, runtime_dir, device)?)
            }
            #[cfg(not(feature = "accelerator"))]
            (_, Some(_)) => {
                return Err(
                    "GPU/NPU ranking requires a binary built with --features accelerator".into(),
                );
            }
        };
        Ok(Self { backend })
    }

    /// Independent CPU caches over the same weights. Device requests stay serial.
    pub fn cpu_worker(&self) -> Option<Self> {
        match &self.backend {
            Backend::Cpu(ranker) => Some(Self {
                backend: Backend::Cpu(Reranker::new(ranker.model().clone())),
            }),
            #[cfg(feature = "accelerator")]
            Backend::Accelerator(_) => None,
        }
    }

    /// Enrich a snapshot with proven pinyin paths, then score its actual menu.
    /// A cancelled result must not be applied to the live session.
    pub fn refine(
        &mut self,
        session: &mut SessionSnapshot,
        decoder: &Decoder,
        mut still_current: impl FnMut() -> bool,
    ) -> Result<Option<Promotion>> {
        if !still_current() {
            return Ok(None);
        }
        let additional = self.backend.recall(
            decoder,
            &session.input,
            &session.context,
            &mut still_current,
        )?;
        let Some(additional) = additional else {
            return Ok(None);
        };
        let included = session.include_candidates(&additional);
        if !still_current() {
            return Ok(None);
        }
        let promotion = self.score_candidates(session, &included, &mut still_current)?;
        Ok(promotion.filter(|_| still_current()))
    }

    fn score_candidates(
        &mut self,
        session: &SessionSnapshot,
        included: &[usize],
        still_current: impl FnMut() -> bool,
    ) -> Result<Option<Promotion>> {
        let SessionSnapshot {
            input,
            context,
            candidates,
            learning,
            ..
        } = session;
        let personal = learning.as_deref().filter(|learning| learning.contextual());
        let mut considered = shortlist(input, context, candidates, personal.is_some());
        if !considered.is_empty() {
            // Single characters share a single next-character distribution.
            let eligible = |&i: &usize| candidates[i].competes_with(&candidates[0], input);
            let singles = candidates
                .iter()
                .enumerate()
                .filter_map(|(i, c)| {
                    let mut chars = c.text.chars();
                    matches!(
                        (chars.next(), chars.next()),
                        (Some('\u{4e00}'..='\u{9fff}'), None)
                    )
                    .then_some(i)
                })
                .filter(eligible)
                .take(64);
            for index in included.iter().copied().filter(eligible).chain(singles) {
                if !considered.contains(&index) {
                    considered.push(index);
                }
            }
        }
        if considered.len() < 2 {
            return Ok(Some(Promotion {
                prior_scale: 1.0,
                margin: PROMOTION_MARGIN,
                index: None,
                order: Vec::new(),
                scores: Vec::new(),
                feedback: false,
            }));
        }
        let considered_candidates = || considered.iter().map(|&i| &candidates[i]);
        let texts: Vec<&str> = considered_candidates().map(|c| c.text.as_str()).collect();
        // A bare initial has no syllable evidence for a public language-model prior.
        // Personal learning also keeps the existing no-context leader protection.
        let (language, all_known) = if single_initial(input)
            || (context.is_empty()
                && matches!(
                    candidates[0].source,
                    CandidateSource::ExactDictionary | CandidateSource::User
                )) {
            (vec![0.0; texts.len()], false)
        } else {
            let Some(result) = self.language_scores(
                context,
                &texts,
                candidates[0].source == CandidateSource::Composed,
                still_current,
            )?
            else {
                return Ok(None);
            };
            result
        };
        let language: Vec<_> = considered.iter().copied().zip(language).collect();
        let feedback = personal.is_some()
            && all_known
            && language.iter().any(|&(_, score)| score != 0.0)
            && matches!(
                candidates[0].source,
                CandidateSource::ExactDictionary | CandidateSource::User
            );
        let (personal, counts) = match personal {
            Some(learning) => (
                learning.personal_scores(input, context, considered_candidates()),
                learning.counts(input, considered_candidates()),
            ),
            None => (vec![0.0; considered.len()], vec![0; considered.len()]),
        };
        let (scores, prior_scale, margin) = fuse_scores(
            candidates,
            context,
            &language,
            &personal,
            &counts,
            &candidates[0].source,
            candidates[0].score,
        );
        Ok(Some(Promotion {
            index: best_promotion(&scores, margin),
            order: scored_order(&scores),
            prior_scale,
            margin,
            scores,
            feedback,
        }))
    }

    fn language_scores(
        &mut self,
        context: &str,
        texts: &[&str],
        composed_leader: bool,
        still_current: impl FnMut() -> bool,
    ) -> Result<Option<(Vec<f32>, bool)>> {
        let window = self.backend.context_length();
        // A prior must cover the whole candidate, including long dictionary macros, and the
        // character vocabulary maps letters in entries such as B站 to UNK. Either way the
        // group prior stays neutral rather than favouring a distorted likelihood.
        let neutral = || Some((vec![0.0; texts.len()], false));
        if texts.iter().any(|text| {
            text.chars().count() >= window || text.bytes().any(|b| b.is_ascii_alphabetic())
        }) {
            return Ok(neutral());
        }
        let known: Vec<_> = texts
            .iter()
            .enumerate()
            .filter_map(|(index, text)| {
                text.chars()
                    .all(|character| self.backend.contains_character(character))
                    .then_some(index)
            })
            .collect();
        // UNK describes every missing character together, not the specific candidate. Without
        // a representable leader there is no comparable language prior for a promotion.
        if known.first() != Some(&0) || known.len() < 2 {
            return Ok(neutral());
        }
        let known_texts: Vec<_> = known.iter().map(|&index| texts[index]).collect();
        let known_scores = self
            .backend
            .log_probabilities(context, &known_texts, still_current)?;
        let Some(known_scores) = known_scores else {
            return Ok(None);
        };
        if !known_scores.iter().all(|score| score.is_finite()) {
            return Err("nonfinite language score for full-input candidate".into());
        }
        // An unrepresented candidate gets no language advantage over the leader; dictionary
        // evidence and explicit personal choices still apply to it.
        let mut scores = vec![known_scores[0]; texts.len()];
        let leader_length = texts[0].chars().count() as f32;
        let all_known = known.len() == texts.len();
        for (&index, score) in known.iter().zip(known_scores) {
            // A shared denominator keeps extra segmentation from diluting its token costs.
            scores[index] = if composed_leader {
                score * (texts[index].chars().count() as f32 / leader_length)
            } else {
                score
            };
        }
        Ok(Some((scores, all_known)))
    }
}

pub(crate) fn fuse_scores(
    candidates: &[Candidate],
    context: &str,
    language: &[(usize, f32)],
    personal: &[f32],
    counts: &[u32],
    leader_source: &CandidateSource,
    leader_score: f32,
) -> (Vec<CandidateScore>, f32, f32) {
    let has_language = language.iter().any(|&(_, score)| score != 0.0);
    let (dictionary_weight, margin) = match leader_source {
        // Path costs, likelihood and the promotion margin use the same denominator.
        CandidateSource::Composed if has_language => {
            let len = candidates[0].text.chars().count() as f32;
            (0.5 / len, 1.0 / len)
        }
        CandidateSource::ExactDictionary if has_language => (STATIC_GAP_PENALTY, 0.05),
        CandidateSource::ExactDictionary | CandidateSource::User => {
            (STATIC_GAP_PENALTY, PROMOTION_MARGIN)
        }
        _ => (0.0, PROMOTION_MARGIN),
    };
    // Neutral language evidence must preserve explicit choices. A scored User leader
    // must not flatten static gaps merely because personal ordering moved it first.
    let reference = if *leader_source == CandidateSource::User && has_language {
        language
            .iter()
            .map(|&(index, _)| candidates[index].score)
            .fold(leader_score, f32::max)
    } else {
        leader_score
    };
    let mut scores: Vec<_> = language
        .iter()
        .zip(personal)
        .zip(counts)
        .map(|((&(index, language), &personal), &count)| CandidateScore {
            index,
            language,
            recency: if language != 0.0
                && !candidates[index].source.is_correction()
                && candidates[index].text.chars().nth(1).is_some()
                && context.contains(&candidates[index].text)
            {
                0.5
            } else {
                0.0
            },
            personal,
            count,
            dictionary: -dictionary_weight * (reference - candidates[index].score).max(0.0),
            frequency: 0.15 * (count as f32).ln_1p(),
            total: 0.0,
        })
        .collect();
    let prior_scale = if scores
        .iter()
        .any(|score| score.personal != 0.0 || score.count > 0)
    {
        let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
        for score in &scores {
            let base = score.language + score.dictionary + score.recency;
            low = low.min(base);
            high = high.max(base);
        }
        (high - low).max(1.0)
    } else {
        1.0
    };
    for score in &mut scores {
        score.total = (score.language + score.dictionary + score.recency) / prior_scale
            + score.personal
            + score.frequency;
    }
    (scores, prior_scale, margin / prior_scale)
}

impl Promotion {
    /// Compute original index -> final slot once for both menu and feedback.
    pub(crate) fn apply(
        &self,
        input: &str,
        candidates: &mut [Candidate],
        contextual: bool,
    ) -> Option<Vec<(usize, f32)>> {
        if self.index.is_none() && self.order.is_empty() && !self.feedback {
            return None;
        }
        let has_correction = candidates
            .iter()
            .any(|c| c.converts(input) && c.source.is_correction());
        let movable =
            |c: &Candidate| !has_correction || contextual || c.source != CandidateSource::User;
        let mut target: Vec<_> = (0..candidates.len()).collect();
        if let Some(index) = self.index {
            let preferred = &candidates[index];
            if !has_correction {
                target[..=index].rotate_left(1);
            } else if preferred.converts(input) && movable(preferred) {
                // Rotate within the same correction class, skipping protected choices.
                let mut slot = index;
                for previous in (0..index).rev() {
                    let c = &candidates[previous];
                    if movable(c) && c.competes_with(preferred, input) {
                        target[previous] = slot;
                        slot = previous;
                    }
                }
                target[index] = slot;
            }
        }
        if !self.order.is_empty() {
            let leader = target.iter().position(|&slot| slot == 0).unwrap();
            let ranked = self.order.iter().copied().filter(|&i| {
                i != leader
                    && movable(&candidates[i])
                    && candidates[i].competes_with(&candidates[leader], input)
            });
            let mut slots: Vec<_> = ranked.clone().map(|i| target[i]).collect();
            slots.sort_unstable();
            for (i, slot) in ranked.zip(slots) {
                target[i] = slot;
            }
        }
        let feedback = (self.feedback && contextual).then(|| {
            self.scores
                .iter()
                .map(|s| (target[s.index], s.language))
                .collect()
        });
        for i in 0..target.len() {
            while target[i] != i {
                let next = target[i];
                candidates.swap(i, next);
                target.swap(i, next);
            }
        }
        feedback
    }
}

pub(crate) const PROMOTION_MARGIN: f32 = 0.25;
const STATIC_GAP_PENALTY: f32 = 2.0;

fn best_promotion(scores: &[CandidateScore], margin: f32) -> Option<usize> {
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i].total > scores[best].total {
            best = i;
        }
    }
    (best != 0 && scores[best].total > scores[0].total + margin).then(|| scores[best].index)
}

fn scored_order(scores: &[CandidateScore]) -> Vec<usize> {
    let mut sorted: Vec<_> = scores.iter().collect();
    sorted.sort_by(|a, b| {
        if a.total == b.total {
            a.index.cmp(&b.index)
        } else {
            b.total.total_cmp(&a.total)
        }
    });
    sorted.into_iter().map(|score| score.index).collect()
}

fn shortlist(
    input: &str,
    context: &str,
    candidates: &[Candidate],
    // Contextual learning may overrule the leader that is otherwise protected.
    personal: bool,
) -> Vec<usize> {
    const LIMIT: usize = 16;
    let Some(leader) = candidates.first() else {
        return Vec::new();
    };
    if !leader.converts(input)
        || (!personal
            && (single_initial(input)
                || leader.source == CandidateSource::User
                || (context.is_empty() && leader.source == CandidateSource::ExactDictionary)))
    {
        return Vec::new();
    }
    let mut eligible =
        (0..candidates.len()).filter(|&i| candidates[i].competes_with(leader, input));
    let mut selected: Vec<usize> = eligible.by_ref().take(LIMIT - 2).collect();
    for i in eligible.clone() {
        if selected.len() == LIMIT {
            break;
        }
        let length = candidates[i].text.chars().count();
        if !selected
            .iter()
            .any(|&index| candidates[index].text.chars().count() == length)
        {
            selected.push(i);
        }
    }
    for i in eligible {
        if selected.len() == LIMIT {
            break;
        }
        if !selected.contains(&i) {
            selected.push(i);
        }
    }
    selected
}

#[cfg(test)]
mod tests;
