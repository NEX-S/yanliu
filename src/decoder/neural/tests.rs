use super::*;
use crate::Dictionary;
use chinese_ime_lm::SentenceModel;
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
        let (arcs, longest) =
            decoder.neural_arcs(&scanned, |ch| reranker.model().contains_character(ch));
        assert_eq!(longest, expected);
        assert!(arcs[0].iter().any(|arc| arc.character == '西'));
        assert_eq!(
            arcs[0].iter().any(|arc| arc.character == '现'),
            input != "xi'an"
        );
    }
    for input in ["xiani", "nihao", "x"] {
        let (_, longest) = decoder.neural_arcs(&scan_input(input).unwrap(), |ch| {
            reranker.model().contains_character(ch)
        });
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
            super::super::extended_score(0.0, west.prior(), false),
            peace.prior(),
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
