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
        let low = scores
            .iter()
            .map(|score| score.language + score.dictionary + score.recency)
            .fold(f32::INFINITY, f32::min);
        let high = scores
            .iter()
            .map(|score| score.language + score.dictionary + score.recency)
            .fold(f32::NEG_INFINITY, f32::max);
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

    #[cfg(test)]
    pub(crate) fn for_test(index: Option<usize>, order: &[usize]) -> Self {
        Self {
            prior_scale: 1.0,
            margin: PROMOTION_MARGIN,
            index,
            order: order.to_vec(),
            scores: Vec::new(),
            feedback: false,
        }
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
mod tests {
    use super::*;
    use crate::{Decoder, Dictionary, Session, learning::Learning};
    use std::io::Cursor;

    fn candidate(text: &str, consumed: usize, source: CandidateSource) -> Candidate {
        Candidate {
            text: text.into(),
            consumed,
            source,
            score: 1.0,
        }
    }

    fn snapshot(input: &str, context: &str, candidates: &[Candidate]) -> SessionSnapshot {
        SessionSnapshot {
            revision: 0,
            input: input.into(),
            context: context.into(),
            candidates: candidates.to_vec(),
            learning: None,
        }
    }

    fn model() -> Model {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("data/models/sentence-model.safetensors");
        Model::load(&path, "cpu", None)
            .expect("download the pinned model with scripts/fetch_assets.py")
    }

    #[test]
    fn repeated_word_breaks_a_close_homophone_tie_in_its_own_context() {
        let candidates =
            ["链接", "连接"].map(|text| candidate(text, 7, CandidateSource::ExactDictionary));
        for (context, winner) in [
            ("重新建立网络连接后，检查", Some(1)),
            ("复制网页链接后，检查", None),
            ("检查", None),
        ] {
            let (scores, _, margin) = fuse_scores(
                &candidates,
                context,
                &[(0, -2.0), (1, -2.0)],
                &[0.0; 2],
                &[0; 2],
                &candidates[0].source,
                candidates[0].score,
            );
            assert_eq!(best_promotion(&scores, margin), winner);
        }
    }

    #[test]
    fn evidence_for_one_changed_character_is_not_diluted_by_a_long_sentence() {
        for text in ["输入", "检查中文输入"] {
            let mut candidates = [text, &text.replace('入', "出")]
                .map(|word| candidate(word, 12, CandidateSource::Composed));
            candidates[1].score = candidates[0].score - 1.0;
            let len = text.chars().count() as f32;
            for (advantage, expected) in [(1.4, None), (1.6, Some(1))] {
                let (scores, _, margin) = fuse_scores(
                    &candidates,
                    "",
                    &[(0, -3.0), (1, -3.0 + advantage / len)],
                    &[0.0; 2],
                    &[0; 2],
                    &candidates[0].source,
                    candidates[0].score,
                );
                assert_eq!(best_promotion(&scores, margin), expected);
            }
        }
    }

    #[test]
    fn scored_order_keeps_the_promotion_margin_and_menu_indices() {
        let scores: Vec<_> = [(0, 0.0), (5, 0.2), (1, 0.1), (4, 0.2), (2, -0.0)]
            .into_iter()
            .map(|(index, total)| CandidateScore {
                index,
                total,
                language: total,
                dictionary: 0.0,
                recency: 0.0,
                personal: 0.0,
                count: 0,
                frequency: 0.0,
            })
            .collect();
        let order = scored_order(&scores);
        assert_eq!(order, [4, 5, 1, 0, 2]);
        assert_eq!(
            scores.iter().map(|score| score.index).collect::<Vec<_>>(),
            [0, 5, 1, 4, 2]
        );
        assert_eq!(best_promotion(&scores, PROMOTION_MARGIN), None);
    }

    #[test]
    fn empty_personal_state_preserves_base_promotions() {
        let mut model = model();
        let candidates = [
            candidate("现", 4, CandidateSource::Composed),
            candidate("西安", 4, CandidateSource::Composed),
            candidate("线", 4, CandidateSource::Composed),
        ];
        for context in ["", "我去", "此时此刻", "乘火车前往"] {
            let mut session = snapshot("xian", context, &candidates);
            let base = model
                .score_candidates(&session, &[], || true)
                .unwrap()
                .unwrap();
            session.learning = Some(Arc::new(Learning::new(true)));
            let personal = model
                .score_candidates(&session, &[], || true)
                .unwrap()
                .unwrap();
            assert_eq!(base.index, personal.index, "context={context}");
            assert_eq!(personal.prior_scale, 1.0);
            assert_eq!(
                serde_json::to_value(base).unwrap(),
                serde_json::to_value(personal).unwrap()
            );
        }
    }

    #[test]
    fn composed_candidates_compete_under_the_same_language_and_static_prior() {
        let mut model = model();
        let mut candidates = [
            candidate("现", 4, CandidateSource::ExactDictionary),
            candidate("西安", 4, CandidateSource::Composed),
        ];
        let raw = model
            .language_scores("我去", &["现", "西安"], false, || true)
            .unwrap()
            .unwrap()
            .0;
        assert!(raw[1] > raw[0] + PROMOTION_MARGIN);
        let result = model
            .score_candidates(&snapshot("xian", "我去", &candidates), &[], || true)
            .unwrap()
            .unwrap();
        assert_eq!(result.index, Some(1));
        assert_eq!(result.scores[1].language, raw[1]);
        assert_eq!(result.scores[1].dictionary, 0.0);
        candidates[1].score = 0.5;
        let result = model
            .score_candidates(&snapshot("xian", "我去", &candidates), &[], || true)
            .unwrap()
            .unwrap();
        assert_eq!(result.scores[1].language, raw[1]);
        assert_eq!(result.scores[1].dictionary, -1.0);
    }

    #[test]
    fn user_leader_preserves_dictionary_gaps_between_considered_candidates() {
        let mut model = model();
        let candidates = [
            candidate("你", 2, CandidateSource::ExactDictionary),
            candidate("泥", 2, CandidateSource::ExactDictionary),
            candidate("拟", 2, CandidateSource::ExactDictionary),
        ];
        let mut session = snapshot("ni", "道路上的", &candidates);
        session.learning = Some(Arc::new(Learning::new(true)));
        for (candidate, score) in session.candidates.iter_mut().zip([3.0, 2.0, 1.0]) {
            candidate.score = score;
        }
        let before = model
            .score_candidates(&session, &[], || true)
            .unwrap()
            .unwrap();
        assert!(before.scores.iter().any(|score| score.language != 0.0));
        assert!(before.scores[0].dictionary > before.scores[1].dictionary);
        let expected: Vec<_> = before
            .scores
            .iter()
            .map(|score| {
                (
                    session.candidates[score.index].text.clone(),
                    score.dictionary.to_bits(),
                )
            })
            .collect();
        session.candidates.rotate_right(1);
        session.candidates[0].source = CandidateSource::User;
        let after = model
            .score_candidates(&session, &[], || true)
            .unwrap()
            .unwrap();
        for (text, dictionary) in expected {
            let actual = after
                .scores
                .iter()
                .find(|score| session.candidates[score.index].text == text)
                .unwrap();
            assert_eq!(actual.dictionary.to_bits(), dictionary, "{text}");
        }
    }

    #[test]
    fn adaptive_feedback_requires_a_known_language_group_and_a_dictionary_leader() {
        let candidates = [
            candidate("你", 2, CandidateSource::ExactDictionary),
            candidate("泥", 2, CandidateSource::Composed),
        ];
        let mut session = snapshot("ni", "道路上的", &candidates);
        session.learning = Some(Arc::new(Learning::new(true)));
        let mut model = model();
        assert!(
            model
                .score_candidates(&session, &[], || true)
                .unwrap()
                .unwrap()
                .feedback
        );
        session.candidates[0].source = CandidateSource::Composed;
        assert!(
            !model
                .score_candidates(&session, &[], || true)
                .unwrap()
                .unwrap()
                .feedback
        );
        session.candidates[0].source = CandidateSource::ExactDictionary;
        for text in ["B站", "㨎"] {
            session.candidates[1].text = text.into();
            assert!(
                !model
                    .score_candidates(&session, &[], || true)
                    .unwrap()
                    .unwrap()
                    .feedback
            );
        }
        session.candidates[1].text = "泥".into();
        session.context.clear();
        assert!(
            !model
                .score_candidates(&session, &[], || true)
                .unwrap()
                .unwrap()
                .feedback
        );
    }

    #[test]
    fn correction_candidates_do_not_steal_an_ordinary_session_promotion() {
        let decoder = Arc::new(Decoder::new(
            Dictionary::from_rime_reader(Cursor::new(
                "...\n现\txian\t100\n西安\txi an\t100\n轩\txuan\t1000000\n",
            ))
            .unwrap(),
        ));
        let mut session = Session::new(decoder.clone(), None);
        session.set_context("我去");
        session.insert("xian").unwrap();
        let mut snapshot = session.snapshot();
        assert!(
            snapshot
                .candidates
                .iter()
                .any(|c| { c.text == "轩" && c.source.is_correction() })
        );
        let decision = model()
            .refine(&mut snapshot, &decoder, || true)
            .unwrap()
            .unwrap();
        assert!(
            decision
                .scores
                .iter()
                .all(|s| { !snapshot.candidates[s.index].source.is_correction() })
        );
        let index = decision.index.unwrap();
        assert_eq!(snapshot.candidates[index].text, "西安");
        assert!(
            session
                .apply_candidates(
                    snapshot.revision,
                    snapshot.candidates,
                    &crate::model::Promotion::for_test(Some(index), &decision.order)
                )
                .is_some()
        );
        assert_eq!(session.candidates()[0].text, "西安");
    }

    #[test]
    fn common_dictionary_spelling_survives_a_weak_language_prior() {
        let decoder = Arc::new(Decoder::new(
            Dictionary::from_rime_reader(Cursor::new(
                "...\n开源\tkai yuan\t75955\n开元\tkai yuan\t2\n",
            ))
            .unwrap(),
        ));
        let mut model = model();
        for context in ["", "这个项目准备", "代码仓库已经公开，项目正式"] {
            for contextual in [false, true] {
                let learning = contextual.then(|| Arc::new(Learning::new(true)));
                let mut session = Session::new(decoder.clone(), learning);
                session.set_context(context);
                session.insert("kaiyuan").unwrap();
                assert_eq!(session.candidates()[0].text, "开源");
                let mut snapshot = session.snapshot();
                let result = model
                    .refine(&mut snapshot, &decoder, || true)
                    .unwrap()
                    .unwrap();
                assert!(
                    session
                        .apply_candidates(snapshot.revision, snapshot.candidates, &result)
                        .is_some()
                );
                assert_eq!(session.candidates()[0].text, "开源");
            }
        }
    }

    #[test]
    fn neutral_language_prior_does_not_revoke_an_explicit_choice() {
        let decoder = Arc::new(Decoder::new(
            Dictionary::from_rime_reader(Cursor::new(
                "...\n避战\tbi zhan\t1000000\nB站\tbi zhan\t1\n",
            ))
            .unwrap(),
        ));
        let learning = Arc::new(Learning::new(true));
        let mut session = Session::new(decoder.clone(), Some(learning));
        session.set_context("视频");
        session.insert("bizhan").unwrap();
        let chosen = session
            .candidates()
            .iter()
            .position(|candidate| candidate.text == "B站")
            .unwrap();
        session.select(chosen).unwrap();
        session.reset();
        session.set_context("视频");
        session.insert("bizhan").unwrap();
        assert_eq!(session.candidates()[0].text, "B站");
        assert_eq!(session.candidates()[0].source, CandidateSource::User);
        let mut snapshot = session.snapshot();
        let result = model()
            .refine(&mut snapshot, &decoder, || true)
            .unwrap()
            .unwrap();
        assert!(
            session
                .apply_candidates(snapshot.revision, snapshot.candidates, &result)
                .is_some()
        );
        assert_eq!(session.candidates()[0].text, "B站");
        assert_eq!(session.candidates()[0].source, CandidateSource::User);
    }

    #[test]
    fn facts_use_consumed_input_instead_of_character_count() {
        assert!(candidate("现", 4, CandidateSource::Composed).converts("xian"));
        assert!(candidate("西安", 4, CandidateSource::Composed).converts("xian"));
        assert!(!candidate("西", 2, CandidateSource::Composed).converts("xian"));
        assert!(!candidate("西安", 4, CandidateSource::Completion).converts("xian"));
    }

    #[test]
    fn shortlist_protects_leader_and_reserves_length_diversity() {
        let mut candidates = vec![candidate("现", 4, CandidateSource::Composed); 20];
        candidates[18].text = "西安".into();
        let mut expected: Vec<_> = (0..14).collect();
        expected.extend([18, 14]);
        assert_eq!(shortlist("xian", "我去", &candidates, false), expected);
        candidates[19].text = "西安市".into();
        expected[15] = 19;
        assert_eq!(shortlist("xian", "我去", &candidates, false), expected);
        candidates[0].source = CandidateSource::ExactDictionary;
        assert!(shortlist("xian", "", &candidates, false).is_empty());
        assert_eq!(shortlist("xian", "我去", &candidates, false), expected);
        candidates[0].source = CandidateSource::User;
        assert!(shortlist("xian", "我去", &candidates, false).is_empty());
        assert_eq!(shortlist("xian", "我去", &candidates, true), expected);
        candidates[0].source = CandidateSource::Composed;
        candidates[0].consumed = 2;
        assert!(shortlist("xian", "我去", &candidates, true).is_empty());
    }

    #[test]
    fn contextual_single_character_scores_reach_beyond_the_word_shortlist() {
        let mut dictionary = "...\n".to_string();
        for character in "及级即集极急几己既纪机鸡记季继济".chars() {
            dictionary.push_str(&format!("{character}\tji\t1000\n"));
        }
        dictionary.push_str("剂\tji\t1\n");
        let decoder = Arc::new(Decoder::new(
            Dictionary::from_rime_reader(Cursor::new(dictionary)).unwrap(),
        ));
        let mut session = Session::new(decoder, None);
        session.set_context("医生调整了药物的");
        session.insert("ji").unwrap();
        let snapshot = session.snapshot();
        let index = snapshot
            .candidates
            .iter()
            .position(|c| c.text == "剂")
            .unwrap();
        assert!(index >= 16);
        let promotion = model()
            .score_candidates(&snapshot, &[], || true)
            .unwrap()
            .unwrap();
        let score = promotion
            .scores
            .iter()
            .find(|score| score.index == index)
            .unwrap();
        assert!(score.language.is_finite() && score.language < 0.0);
        assert_eq!(session.candidates(), snapshot.candidates);
    }

    #[test]
    fn single_initials_use_only_personal_scores_even_with_context_and_learned_user_source() {
        let decoder = Arc::new(Decoder::new(
            Dictionary::from_rime_reader(Cursor::new("...\n了\tle\t1000\n来\tlai\t100\n")).unwrap(),
        ));
        let mut model = model();
        assert!(
            model
                .language_scores("我马上", &["了", "来"], false, || true)
                .unwrap()
                .unwrap()
                .0
                .iter()
                .all(|s| *s < 0.0)
        );
        for contextual in [false, true] {
            let learning = Arc::new(Learning::new(contextual));
            let mut session = Session::new(decoder.clone(), Some(learning));
            session.set_context("我马上");
            session.insert("l").unwrap();
            for learned in [false, true] {
                if learned {
                    let index = session
                        .candidates()
                        .iter()
                        .position(|c| c.text == "来")
                        .unwrap();
                    assert_eq!(session.select(index).as_deref(), Some("来"));
                    session.reset();
                    session.set_context("我马上");
                    session.insert("l").unwrap();
                    assert_eq!(session.candidates()[0].source, CandidateSource::User);
                }
                let result = model
                    .score_candidates(&session.snapshot(), &[], || true)
                    .unwrap()
                    .unwrap();
                if contextual {
                    assert_eq!(result.scores.len(), 2);
                    assert!(result.scores.iter().all(|score| score.language == 0.0));
                    if learned {
                        assert!(result.scores.iter().any(|score| score.personal != 0.0));
                    }
                } else {
                    assert!(result.scores.is_empty());
                }
            }
        }
        let candidates = [
            candidate("了", 1, CandidateSource::ExactDictionary),
            candidate("来", 1, CandidateSource::ExactDictionary),
        ];
        for initial in b"bpmfdtnlgkhjqxrzcsywBPMFDTNLGKHJQXRZCSYW" {
            let input = char::from(*initial).to_string();
            assert!(shortlist(&input, "前文", &candidates, false).is_empty());
            assert_eq!(shortlist(&input, "前文", &candidates, true), [0, 1]);
        }
        for vowel in ["a", "e", "o"] {
            assert_eq!(shortlist(vowel, "前文", &candidates, false), [0, 1]);
        }
    }

    #[test]
    fn letters_and_overlong_candidates_neutralize_the_language_prior() {
        let mut model = model();
        assert_eq!(
            model
                .language_scores("视频", &["避战", "必占", "B站"], false, || true)
                .unwrap()
                .unwrap()
                .0,
            vec![0.0; 3]
        );
        let long = "字".repeat(342);
        assert_eq!(
            model
                .language_scores("前文", &[&long, "你"], false, || true)
                .unwrap()
                .unwrap()
                .0,
            vec![0.0; 2]
        );
        assert!(
            model
                .language_scores("视频", &["避战", "必占"], false, || true)
                .unwrap()
                .unwrap()
                .0
                .iter()
                .all(|score| *score < 0.0)
        );
        let candidates = [
            candidate("避战", 6, CandidateSource::Composed),
            candidate("必占", 6, CandidateSource::Composed),
            candidate("B站", 6, CandidateSource::ExactDictionary),
        ];
        assert_eq!(
            model
                .score_candidates(&snapshot("bizhan", "视频", &candidates), &[], || true)
                .unwrap()
                .unwrap()
                .index,
            None
        );
    }

    #[test]
    fn unknown_characters_have_no_language_advantage_over_the_leader() {
        let mut model = model();
        let sentence_model = match &model.backend {
            Backend::Cpu(reranker) => reranker.model(),
            #[cfg(feature = "accelerator")]
            Backend::Accelerator(_) => unreachable!("the test fixture loads the CPU model"),
        };
        for character in ['如', '入', '对'] {
            assert!(sentence_model.contains_character(character));
        }
        for character in ['㨎', '𠮷'] {
            assert!(!sentence_model.contains_character(character));
        }
        let known = model
            .language_scores("出", &["如", "入"], false, || true)
            .unwrap()
            .unwrap()
            .0;
        let mixed = model
            .language_scores("出", &["如", "㨎", "入"], false, || true)
            .unwrap()
            .unwrap()
            .0;
        assert_eq!(mixed, vec![known[0], known[0], known[1]]);
        assert!(
            known[1] > known[0],
            "known homophones must still use context"
        );
        assert_eq!(
            model
                .language_scores("出", &["㨎", "如", "入"], false, || true)
                .unwrap()
                .unwrap()
                .0,
            vec![0.0; 3]
        );
        let scores = model
            .language_scores("好", &["对", "㨎", "𠮷"], false, || true)
            .unwrap()
            .unwrap()
            .0;
        assert_eq!(scores, vec![0.0; 3]);
    }

    #[test]
    fn full_candidate_likelihood_uses_the_leaders_length_and_keeps_oov_tied() {
        let mut model = model();
        let texts = ["手间吗", "手机按摩", "现", "㨎㨎㨎㨎㨎"];
        let raw = match &mut model.backend {
            Backend::Cpu(reranker) => reranker
                .log_probabilities("可以借用一下洗", &texts[..3], || true)
                .unwrap(),
            #[cfg(feature = "accelerator")]
            Backend::Accelerator(_) => unreachable!("the test fixture loads the CPU model"),
        };
        let scores = model
            .language_scores("可以借用一下洗", &texts, true, || true)
            .unwrap()
            .unwrap()
            .0;
        assert_eq!(scores[0], raw[0]);
        assert_eq!(scores[1], raw[1] * (4.0 / 3.0));
        assert_eq!(scores[2], raw[2] * (1.0 / 3.0));
        assert_eq!(scores[3], scores[0]);

        let input = "shoujianma";
        let candidates: Vec<_> = texts
            .iter()
            .map(|text| candidate(text, input.len(), CandidateSource::Composed))
            .collect();
        let mut session = snapshot(input, "可以借用一下洗", &candidates);
        let composed = model
            .score_candidates(&session, &[], || true)
            .unwrap()
            .unwrap();
        assert_eq!(composed.scores[1].language, scores[1]);
        for source in [CandidateSource::ExactDictionary, CandidateSource::User] {
            session.candidates[0].source = source;
            session.learning = Some(Arc::new(Learning::new(true)));
            let direct = model
                .score_candidates(&session, &[], || true)
                .unwrap()
                .unwrap();
            assert_eq!(direct.scores[1].language, raw[1]);
            assert_eq!(direct.scores[3].language, raw[0]);
        }
    }

    #[test]
    fn an_explicit_unknown_character_choice_still_learns() {
        let decoder = Arc::new(Decoder::new(
            Dictionary::from_rime_reader(Cursor::new(
                "...\n如\tru\t4308194\n㨎\tru\t68901\n入\tru\t1000000\n",
            ))
            .unwrap(),
        ));
        let learning = Arc::new(Learning::new(true));
        let mut model = model();
        let sentence_model = match &model.backend {
            Backend::Cpu(reranker) => reranker.model(),
            #[cfg(feature = "accelerator")]
            Backend::Accelerator(_) => unreachable!("the test fixture loads the CPU model"),
        };
        assert!(!sentence_model.contains_character('㨎'));
        let mut session = Session::new(decoder.clone(), Some(learning));
        session.set_context("牛");
        session.insert("ru").unwrap();
        let chosen = session
            .candidates()
            .iter()
            .position(|candidate| candidate.text == "㨎")
            .unwrap();
        session.select(chosen).unwrap();
        session.reset();
        session.set_context("牛");
        session.insert("ru").unwrap();
        assert_eq!(session.candidates()[0].text, "㨎");
        assert_eq!(session.candidates()[0].source, CandidateSource::User);
        let mut snapshot = session.snapshot();
        let result = model
            .refine(&mut snapshot, &decoder, || true)
            .unwrap()
            .unwrap();
        assert!(
            session
                .apply_candidates(snapshot.revision, snapshot.candidates, &result)
                .is_some()
        );
        assert_eq!(session.candidates()[0].text, "㨎");
        assert_eq!(session.candidates()[0].source, CandidateSource::User);
    }

    #[test]
    fn previous_inference_matches_a_fresh_model() {
        let mut used = model();
        let previous = [
            candidate("现", 4, CandidateSource::ExactDictionary),
            candidate("西安", 4, CandidateSource::ExactDictionary),
        ];
        assert_eq!(
            used.score_candidates(&snapshot("xian", "我去", &previous), &[], || true)
                .unwrap()
                .unwrap()
                .index,
            Some(1)
        );
        let input = "wojintianqushangban";
        let candidates = [
            candidate("我今天去上班", input.len(), CandidateSource::Composed),
            candidate("我今天去伤斑", input.len(), CandidateSource::Composed),
        ];
        assert_eq!(
            used.score_candidates(&snapshot(input, "", &candidates), &[], || true)
                .unwrap()
                .unwrap()
                .index,
            model()
                .score_candidates(&snapshot(input, "", &candidates), &[], || true)
                .unwrap()
                .unwrap()
                .index
        );
    }

    #[test]
    fn loading_reports_the_model_path_and_rejects_runtime_mismatch() {
        let missing = Path::new("/nonexistent/yanliu-model.safetensors");
        let error = Model::load(missing, "cpu", None).err().unwrap().to_string();
        assert!(
            error.contains("/nonexistent/yanliu-model.safetensors"),
            "{error}"
        );
        for (device, runtime) in [("cpu", Some(Path::new("runtime"))), ("npu", None)] {
            assert!(Model::load(missing, device, runtime).is_err());
        }
    }

    #[test]
    fn real_model_proposes_existing_full_candidate_and_protects_leader() {
        let mut model = model();
        let mut candidates = vec![
            candidate("现", 4, CandidateSource::ExactDictionary),
            candidate("西", 2, CandidateSource::ExactDictionary),
            candidate("西安", 4, CandidateSource::ExactDictionary),
        ];
        let promote = |model: &mut Model, context: &str, candidates: &[Candidate]| {
            model
                .score_candidates(&snapshot("xian", context, candidates), &[], || true)
                .unwrap()
                .unwrap()
                .index
        };
        assert_eq!(promote(&mut model, "我去", &candidates), Some(2));
        candidates.rotate_right(1);
        assert_eq!(promote(&mut model, "我去", &candidates), None);
        assert_eq!(promote(&mut model, "我们去", &candidates), None);
        candidates[0].source = CandidateSource::ExactDictionary;
        assert_eq!(promote(&mut model, "", &candidates), None);
        candidates[0].source = CandidateSource::User;
        assert_eq!(promote(&mut model, "我去", &candidates), None);
    }
}
