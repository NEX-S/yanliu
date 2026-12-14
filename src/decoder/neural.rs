use super::{
    BEAM, Candidate, CandidateSource, Decoder, SPAN_ENTRIES, ScannedInput, allowed, scan_input,
};
use chinese_ime_lm::{ModelError, Prefix, PrefixCache, Reranker, SentenceModel};
use std::{collections::HashSet, sync::Arc};

#[derive(Clone, Copy)]
struct Edge {
    end: usize,
    character: char,
    prior: f32,
}

struct Path {
    text: String,
    end: usize,
    language: f32,
    score: f32,
    prefix: Option<Arc<Prefix>>,
}

struct Extension<'a> {
    parent: &'a Path,
    character: char,
    end: usize,
    language: f32,
    score: f32,
}

struct Finished {
    candidate: Candidate,
    language: f32,
}

impl Decoder {
    /// Complete dictionary-constrained paths; `None` means the caller cancelled this search.
    pub fn neural_candidates(
        &self,
        raw: &str,
        context: &str,
        reranker: &mut Reranker,
        mut still_current: impl FnMut() -> bool,
    ) -> Result<Option<Vec<Candidate>>, ModelError> {
        if !still_current() {
            return Ok(None);
        }
        let Some(input) = scan_input(raw) else {
            return Ok(Some(Vec::new()));
        };
        let (arcs, longest) = self.neural_arcs(&input, reranker.model());
        // Static recall already retains every one-syllable character. Long targets must not be truncated.
        if longest <= 1 || longest >= reranker.model().context_length() {
            return Ok(Some(Vec::new()));
        }
        if !still_current() {
            return Ok(None);
        }
        let (prepared, root) = reranker.prefix(context, longest)?;
        let model = prepared.model();
        let mut paths = vec![Path {
            text: String::new(),
            end: 0,
            language: 0.0,
            score: 0.0,
            prefix: None,
        }];
        let mut finished: Vec<Finished> = Vec::new();
        let mut search = PrefixCache::default();
        for length in 1..=longest {
            if !still_current() {
                return Ok(None);
            }
            let mut extensions = Vec::new();
            for path in &paths {
                if !still_current() {
                    return Ok(None);
                }
                let prefix = path.prefix.as_deref().unwrap_or(root);
                for arc in &arcs[path.end] {
                    let probability = model
                        .next_log_probability(prefix, arc.character)
                        .expect("DAG characters belong to the model vocabulary");
                    extensions.push(Extension {
                        parent: path,
                        character: arc.character,
                        end: arc.end,
                        language: path.language + probability,
                        score: path.score + arc.prior - 2.0,
                    });
                }
            }
            // Paths at the same depth pay the same per-character cost. Use
            // frequency to guide pruning without changing the model likelihood.
            extensions.sort_unstable_by(|a, b| {
                (b.language + b.score)
                    .total_cmp(&(a.language + a.score))
                    .then(b.score.total_cmp(&a.score))
                    .then_with(|| a.parent.text.cmp(&b.parent.text))
                    .then(a.character.cmp(&b.character))
                    .then(a.end.cmp(&b.end))
            });
            let mut seen = HashSet::new();
            let best = extensions
                .into_iter()
                .filter(|e| seen.insert((&e.parent.text, e.character, e.end)))
                .take(BEAM);
            let mut continuing = Vec::with_capacity(BEAM);
            for extension in best {
                if !still_current() {
                    return Ok(None);
                }
                let mut text = extension.parent.text.clone();
                text.push(extension.character);
                if extension.end == input.key.len() {
                    finished.push(Finished {
                        candidate: Candidate {
                            text,
                            consumed: input.raw_ends[extension.end],
                            source: if length == 1 {
                                CandidateSource::ExactDictionary
                            } else {
                                CandidateSource::Composed
                            },
                            score: extension.score,
                        },
                        language: extension.language / length as f32,
                    });
                } else {
                    continuing.push((extension, text));
                }
            }
            let branches: Vec<_> = continuing
                .iter()
                .map(|(e, text)| (e.parent.prefix.as_deref().unwrap_or(root), text.as_str()))
                .collect();
            let Some(prefixes) = prepared.advance(&branches, &mut search, &mut still_current)
            else {
                return Ok(None);
            };
            paths = continuing
                .into_iter()
                .zip(prefixes)
                .map(|((extension, text), prefix)| Path {
                    text,
                    end: extension.end,
                    language: extension.language,
                    score: extension.score,
                    prefix: Some(prefix),
                })
                .collect();
            finished.sort_by(|a, b| {
                b.language
                    .total_cmp(&a.language)
                    .then(b.candidate.score.total_cmp(&a.candidate.score))
                    .then(a.candidate.text.cmp(&b.candidate.text))
            });
            finished.truncate(BEAM);
            if paths.is_empty() {
                break;
            }
        }
        if !still_current() {
            return Ok(None);
        }
        reranker.retain_prefixes(search);
        Ok(Some(
            finished.into_iter().map(|path| path.candidate).collect(),
        ))
    }

    fn neural_arcs(
        &self,
        input: &ScannedInput<'_>,
        model: &SentenceModel,
    ) -> (Vec<Vec<Edge>>, usize) {
        let n = input.key.len();
        let mut arcs: Vec<Vec<Edge>> = (0..=n).map(|_| Vec::new()).collect();
        let mut longest = vec![0; n + 1];
        for start in (0..n).rev() {
            let Some(maximum) = self.dictionary.longest_syllable(&input.key[start..]) else {
                continue;
            };
            for end in start + 1..=start + maximum {
                if end != n && longest[end] == 0 {
                    continue;
                }
                // Exact rows are unique by text and syllable boundaries. A
                // one-syllable row has only one possible boundary.
                for (entry, character) in self
                    .dictionary
                    .exact(&input.key[start..end])
                    .filter_map(|entry| {
                        let mut characters = entry.text.chars();
                        let character = characters.next()?;
                        (entry.ends.len() == 1
                            && allowed(&entry, start, end, &input.boundaries)
                            && characters.next().is_none()
                            && model.contains_character(character))
                        .then_some((entry, character))
                    })
                    .take(SPAN_ENTRIES)
                {
                    arcs[start].push(Edge {
                        end,
                        character,
                        prior: super::entry_prior(&entry),
                    });
                    longest[start] = longest[start].max(longest[end] + 1);
                }
            }
        }
        (arcs, longest[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dictionary;
    use std::{io::Cursor, sync::Arc};

    fn model() -> Reranker {
        let bytes = std::fs::read("data/models/sentence-model.safetensors").unwrap();
        Reranker::new(Arc::new(SentenceModel::load(&bytes).unwrap()))
    }

    fn decoder() -> Decoder {
        Decoder::new(
            Dictionary::from_rime_reader(Cursor::new(
                "...\n西\txi\t100\n安\tan\t80\n现\txian\t120\n先\txian\t90\n西安\txi an\t200\n你好\tni hao\t100\n",
            ))
            .unwrap(),
        )
    }

    #[test]
    fn arcs_honor_readings_boundaries_and_require_a_complete_path() {
        let decoder = decoder();
        let reranker = model();
        for (input, expected) in [("xian", 2), ("xi'an", 2), ("xian'", 2)] {
            let scanned = scan_input(input).unwrap();
            let (arcs, longest) = decoder.neural_arcs(&scanned, reranker.model());
            assert_eq!(longest, expected);
            assert!(arcs[0].iter().any(|arc| arc.character == '西'));
            assert_eq!(
                arcs[0].iter().any(|arc| arc.character == '现'),
                input != "xi'an"
            );
        }
        for input in ["xiani", "nihao", "x"] {
            let (_, longest) = decoder.neural_arcs(&scan_input(input).unwrap(), reranker.model());
            assert_eq!(longest, 0, "{input}");
        }
        assert!(decoder.decode("nihao").iter().any(|c| c.text == "你好"));
    }

    #[test]
    fn one_character_paths_need_no_neural_recall_even_with_a_closing_apostrophe() {
        let decoder = decoder();
        let mut reranker = model();
        for input in ["xi", "xi'", "XI'"] {
            assert!(
                decoder
                    .decode(input)
                    .iter()
                    .any(|candidate| candidate.text == "西"
                        && candidate.consumed == input.len()
                        && candidate.source != CandidateSource::Completion)
            );
            assert!(
                decoder
                    .neural_candidates(input, "我去", &mut reranker, || true)
                    .unwrap()
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[test]
    fn paths_preserve_raw_consumption_static_scores_and_cancellation() {
        let decoder = decoder();
        let mut reranker = model();
        for input in ["xian", "xi'an", "Xi'An'"] {
            let found = decoder
                .neural_candidates(input, "我去", &mut reranker, || true)
                .unwrap()
                .unwrap();
            assert!(found.iter().any(|candidate| candidate.text == "西安"));
            assert!(found.len() <= BEAM);
            assert!(
                found
                    .iter()
                    .all(|candidate| candidate.consumed == input.len()
                        && candidate.source != CandidateSource::Completion)
            );
            let west = decoder.dictionary.exact("xi").next().unwrap();
            let peace = decoder.dictionary.exact("an").next().unwrap();
            let score = super::super::extended_score(
                super::super::extended_score(0.0, &west, false),
                &peace,
                false,
            );
            assert_eq!(
                found
                    .iter()
                    .find(|c| c.text == "西安")
                    .unwrap()
                    .score
                    .to_bits(),
                score.to_bits()
            );
        }
        let mut calls = 0;
        assert!(
            decoder
                .neural_candidates("xian", "我去", &mut reranker, || {
                    calls += 1;
                    calls < 5
                })
                .unwrap()
                .is_none()
        );
        assert!(
            decoder
                .neural_candidates(&"xi".repeat(64), "", &mut reranker, || true)
                .unwrap()
                .unwrap()
                .is_empty()
        );
    }
}
