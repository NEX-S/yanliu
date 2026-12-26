use super::*;
use crate::{Session, learning::Learning};
use std::{io::Cursor, sync::Arc};

fn decoder(rows: &str) -> Decoder {
    Decoder::new(Dictionary::from_rime_reader(Cursor::new(format!("...\n{rows}"))).unwrap())
}
fn bits(cs: &[Candidate]) -> Vec<(&str, usize, CandidateSource, u32)> {
    cs.iter()
        .map(|c| {
            (
                c.text.as_str(),
                c.consumed,
                c.source.clone(),
                c.score.to_bits(),
            )
        })
        .collect()
}
fn ordinary(d: &Decoder, raw: &str) -> Vec<Candidate> {
    d.decode_ordinary_cached(&scan_input(raw).unwrap(), &mut DecodeCache::default())
}
/// The menu just before missing-letter recovery appends its picks.
fn before_missing(d: &Decoder, raw: &str) -> Vec<Candidate> {
    let mut cs = ordinary(d, raw);
    let limit = cs.len() + CORRECTION_LIMIT;
    d.append_swaps_and_neighbors(&scan_input(raw).unwrap(), &mut cs, limit);
    cs
}
fn states(prefix: &str, count: usize) -> Vec<State> {
    (0..count)
        .map(|i| State {
            text: format!("{prefix}{i:02}"),
            score: 100.0 - i as f32,
            composed: false,
            completion: i == 1,
        })
        .collect()
}
fn exact_score(d: &Decoder, raw: &str, text: &str) -> u32 {
    d.decode(raw)
        .iter()
        .find(|c| c.text == text)
        .unwrap()
        .score
        .to_bits()
}

#[test]
fn tail_completions_beyond_the_beam_keep_the_completion_score() {
    let rows: String = (0..BEAM + 1)
        .map(|i| {
            let text = char::from_u32(0x4e00 + i as u32).unwrap();
            format!("{text}\tdei\t{}\n", 100 - i)
        })
        .collect();
    let d = decoder(&rows);
    let mut candidates = ordinary(&d, "de");
    assert_eq!(candidates.len(), BEAM);
    let limit = candidates.len() + CORRECTION_LIMIT;
    d.append_missing_letters(&scan_input("de").unwrap(), &mut candidates, limit);
    assert_eq!(candidates.len(), BEAM + 1);
    for candidate in &candidates {
        let entry = d
            .dictionary
            .exact("dei")
            .find(|entry| entry.text == candidate.text)
            .unwrap();
        assert_eq!(candidate.consumed, 2);
        assert_eq!(candidate.source, CandidateSource::Completion);
        assert_eq!(
            candidate.score.to_bits(),
            extended_score(0.0, entry.prior(), true).to_bits()
        );
    }
}

#[test]
fn explicit_boundaries_keep_mixed_abbreviations_confirmable_and_learnable() {
    let d = Arc::new(decoder(
        "西安区\txi an qu\t100\n咸区\txian qu\t200\n西\txi\t20\n安\tan\t20\n区\tqu\t20\n咸\txian\t20\n",
    ));
    for raw in ["xi'anq", "xi'an'q", "Xi'AnQ"] {
        let learning = Arc::new(Learning::new(false));
        let mut session = Session::new(d.clone(), Some(learning.clone()));
        session.insert(raw).unwrap();
        let index = session
            .candidates()
            .iter()
            .position(|c| c.text == "西安区" && c.consumed == raw.len())
            .unwrap();
        let candidate = session.candidates()[index].clone();
        assert_eq!(candidate.source, CandidateSource::ExactDictionary, "{raw}");
        assert!(!session.candidates().iter().any(|c| {
            c.text == "咸区"
                && c.consumed == raw.len()
                && c.source == CandidateSource::ExactDictionary
        }));
        assert_eq!(session.select(index).as_deref(), Some("西安区"));
        assert_eq!(session.input(), "");
        assert_eq!(learning.counts(raw, &[candidate]), [1]);
    }
    assert!(d.decode("xianq").iter().any(|c| {
        c.text == "咸区" && c.consumed == 5 && c.source == CandidateSource::Completion
    }));
}

#[test]
fn explicit_abbreviation_does_not_become_a_longer_pinyin_parent() {
    let d = decoder("你好\tni hao\t100\n你会\tni hui\t200\n你\tni\t10\n哈\tha\t10\n啊\ta\t10\n");
    assert!(d.decode("ni'h").iter().any(|c| {
        c.text == "你会" && c.consumed == 4 && c.source == CandidateSource::ExactDictionary
    }));
    let candidates = d.decode("ni'ha");
    assert!(!candidates.iter().any(|c| c.text == "你会啊"));
    assert!(
        candidates
            .iter()
            .any(|c| c.text == "你好" && c.source == CandidateSource::Completion)
    );
}

#[test]
fn single_initial_characters_are_confirmable_but_digraph_completions_are_not_learned() {
    let d = Arc::new(decoder(
        "的\tde\t100\n第\tdi\t10\n你\tni\t100\n片\tpian\t100\n人\tren\t100\n我\two\t100\n是\tshi\t100\n中\tzhong\t100\n吃\tchi\t100\n啊\ta\t1e30\n饿\te\t1e30\n哦\to\t1e30\n嗯\ten\t1e30\n",
    ));
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(d.clone(), Some(learning.clone()));
    for (raw, expected) in [
        ("d", "的"),
        ("n", "你"),
        ("p", "片"),
        ("r", "人"),
        ("w", "我"),
        ("s", "是"),
        ("zh", "中"),
        ("ch", "吃"),
        ("sh", "是"),
    ] {
        session.insert(raw).unwrap();
        assert_eq!(
            bits(session.candidates()),
            bits(&ordinary(&d, raw)),
            "{raw}"
        );
        assert_eq!(session.candidates()[0].text, expected, "{raw}");
        let single = raw.len() == 1;
        assert!(session.candidates().iter().all(|candidate| {
            candidate.consumed == raw.len()
                && candidate.source
                    == if single {
                        CandidateSource::ExactDictionary
                    } else {
                        CandidateSource::Completion
                    }
        }));
        let before = learning.revision();
        assert_eq!(session.select(0).as_deref(), Some(expected));
        assert_eq!(session.input(), "");
        assert_eq!(learning.revision(), before + u64::from(single), "{raw}");
    }
    for (raw, expected) in [("a", "啊"), ("e", "饿"), ("o", "哦"), ("de", "的")] {
        session.insert(raw).unwrap();
        assert_eq!(session.candidates()[0].text, expected, "{raw}");
        assert_eq!(
            session.candidates()[0].source,
            CandidateSource::ExactDictionary,
            "{raw}"
        );
        session.reset();
    }
}

#[test]
fn single_initial_shortcuts_are_single_han_and_never_cached_as_longer_parents() {
    let d = decoder(
        "了\tle\t1000\n来\tlai\t100\n拉\tla\t80\n里\tli\t60\n梁\tliang\t50\n来了\tlai\t40\nΩ\tla\t30\n。\tla\t20\n🙂\tla\t10\n𬭚\tlu\t9\n〇\tling\t8\n啊\ta\t1000\n",
    );
    let mut cache = DecodeCache::default();
    for input in [
        "l", "la", "lai", "l", "li", "lia", "liang", "L", "La", "Lai",
    ] {
        let cached = d.decode_cached(input, &mut cache).unwrap();
        assert_eq!(bits(&cached), bits(&d.decode(input)), "{input}");
        if input.len() == 1 {
            assert!(
                cache.beams[1].is_empty(),
                "shortcut leaked into prefix beam"
            );
            for text in ["了", "来", "𬭚", "〇"] {
                assert!(cached.iter().any(|c| c.text == text
                    && c.consumed == 1
                    && c.source == CandidateSource::ExactDictionary));
            }
            for text in ["来了", "Ω", "。", "🙂"] {
                assert!(cached.iter().any(|c| c.text == text
                    && c.consumed == 1
                    && c.source == CandidateSource::Completion));
            }
        } else {
            assert!(
                cached
                    .iter()
                    .all(|c| c.consumed != 1 || c.source != CandidateSource::ExactDictionary),
                "{input}"
            );
        }
    }
    assert!(
        d.decode("l'").is_empty(),
        "apostrophe is not a bare initial shortcut"
    );
    assert_eq!(d.decode("a")[0].source, CandidateSource::ExactDictionary);
    assert!(
        d.decode("li")
            .iter()
            .any(|c| c.text == "梁" && c.source == CandidateSource::Completion)
    );
}

#[test]
fn reserves_alternative_readings_when_composition_crowds_the_beam() {
    let mut rows = String::new();
    for i in 0..8 {
        rows.push_str(&format!("单{i}\tlian\t{}\n", 100 - i));
        rows.push_str(&format!("前{i}\tli\t1000000000000000000000000000000\n"));
        rows.push_str(&format!("后{i}\tan\t1000000000000000000000000000000\n"));
    }
    rows.push_str("读法甲\tli an\t50\n读法乙\tli an\t49\n");
    let d = decoder(&rows);
    let candidates = d.decode("lian");
    for text in ["读法甲", "读法乙"] {
        assert!(candidates.iter().any(|c| c.text == text
            && c.consumed == 4
            && c.source == CandidateSource::ExactDictionary));
    }
    let prior = ordinary(&d, "lian");
    assert!(prior.len() <= CANDIDATE_LIMIT);
    assert_eq!(&candidates[..prior.len()], prior);
    assert!(candidates.len() <= prior.len() + CORRECTION_LIMIT);
    assert!(candidates[prior.len()..].iter().all(|c| matches!(
        c.source,
        CandidateSource::MissingLetter { .. } | CandidateSource::Completion
    )));
    let split = d.decode("li'an");
    assert!(split.iter().all(|c| !c.text.starts_with('单')));
    for text in ["读法甲", "读法乙"] {
        assert!(split.iter().any(|c| c.text == text && c.consumed == 5));
    }
}

fn cache_decoder() -> Decoder {
    let mut rows = String::from("甲\ta\t1\n甲\taa\t99999999\n乙\tab\t100\n丙\tb\t10\n");
    for i in 0..20 {
        rows.push_str(&format!("词{i}\ta b\t{}\n", 1000 + i));
    }
    decoder(&rows)
}
#[test]
fn appended_frames_keep_only_exact_parents_and_match_fresh() {
    let d = cache_decoder();
    let mut cache = DecodeCache::default();
    for input in [
        "a", "aa", "aab", "aabaa", "aabaab", "a'ab", "a'aba", "a'", "a", "", "A", "''",
    ] {
        assert_eq!(
            bits(&d.decode_cached(input, &mut cache).unwrap_or_default()),
            bits(&d.decode(input)),
            "{input}"
        );
        assert!(cache.beams.iter().flatten().all(|state| !state.completion));
        assert!(cache.beams.iter().all(|beam| beam.len() <= BEAM));
    }
    assert!(cache.input.is_empty());
    assert!(cache.beams.is_empty());
}
#[test]
fn invalid_inputs_decode_to_nothing_and_release_the_cache() {
    let d = cache_decoder();
    let mut cache = DecodeCache::default();
    for input in [
        "".to_owned(),
        "a1".to_owned(),
        "中".to_owned(),
        "'a".to_owned(),
        "a''b".to_owned(),
        "ab''".to_owned(),
        "a".repeat(MAX_INPUT_BYTES + 1),
    ] {
        d.decode_cached("aab", &mut cache).unwrap();
        assert!(!cache.beams.is_empty());
        assert!(d.decode_cached(&input, &mut cache).is_none(), "{input}");
        assert_eq!(cache.input.capacity(), 0);
        assert_eq!(cache.beams.capacity(), 0);
    }
}
#[test]
fn beam_replacement_and_equal_score_rules_survive_truncation() {
    let state = |text: &str, score, composed, completion| State {
        text: text.into(),
        score,
        composed,
        completion,
    };
    let mut states = Vec::new();
    push_state(&mut states, state("same", 9.0, false, true));
    for i in 0..11 {
        push_state(&mut states, state(&format!("x{i}"), 10.0, false, false));
    }
    push_state(&mut states, state("same", -1.0, true, false));
    let same = states.iter().find(|s| s.text == "same").unwrap();
    assert_eq!(same.score.to_bits(), (-1.0f32).to_bits());
    push_state(&mut states, state("same", -1.0, false, false));
    assert!(states.iter().find(|s| s.text == "same").unwrap().composed);
    push_state(&mut states, state("new", 11.0, false, false));
    assert!(!states.iter().any(|s| s.text == "same"));
    push_state(&mut states, state("new", 99.0, true, true));
    assert!(!states.iter().find(|s| s.text == "new").unwrap().completion);

    // A full beam skips lower extensions before building text, except one
    // replacing a completion with the same text.
    let mut beam = Vec::new();
    push_state(&mut beam, state("ab", 9.0, false, true));
    for i in 0..11 {
        push_state(&mut beam, state(&format!("x{i}"), 10.0, false, false));
    }
    let parents = [
        state("y", -4.0, false, false),
        state("a", -5.0, false, false),
    ];
    fn entry(text: &str) -> Entry<'_> {
        Entry {
            text,
            key: "k",
            ends: &[1u16],
            weight: 0.0,
        }
    }
    offer(&mut beam, &parents, &entry("c"), true);
    offer(&mut beam, &parents, &entry("b"), false);
    assert_eq!(beam.len(), BEAM);
    assert!(!beam.iter().any(|s| s.text == "ac"));
    assert!(
        beam.iter()
            .any(|s| s.text == "ab" && !s.completion && s.composed)
    );
}

#[test]
fn transposition_preserves_raw_offsets_boundaries_and_ordinary_tuples() {
    let d = decoder("你好\tni hao\t100\n你\tni\t90\n");
    let score = exact_score(&d, "nihao", "你好");
    for (raw, consumed) in [("inhao", 5), ("in'hao'", 7), ("in'haoq", 6)] {
        let candidates = d.decode(raw);
        let hit = candidates
            .iter()
            .find(|c| c.text == "你好" && c.consumed == consumed)
            .unwrap();
        assert_eq!(
            hit.source,
            CandidateSource::Transposition {
                at: 0,
                ends: vec![2, 5]
            }
        );
        assert_eq!(hit.score.to_bits(), score);
    }
    assert!(
        d.decode("i'nhao")
            .iter()
            .all(|c| !matches!(c.source, CandidateSource::Transposition { .. }))
    );
    assert!(d.decode("inh'ao").iter().all(|c| c.text != "你好"));
    for raw in ["nihao", "inh", "inhao", "in'hao'"] {
        let prior = ordinary(&d, raw);
        assert_eq!(&d.decode(raw)[..prior.len()], prior);
    }
    let candidates = decoder("安\tnax\t10\n安\ta n\t100\n").decode("na");
    let hits: Vec<_> = candidates
        .iter()
        .filter(|c| c.text == "安" && c.consumed == 2)
        .collect();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].source, CandidateSource::Completion);
}
#[test]
fn transposition_keeps_the_reading_of_a_tied_word() {
    let mut rows = String::from("西安\txi an\t9\n西安\txian\t9\n");
    // A larger table exercises the ordering across spelling groups.
    for i in 0..31 {
        rows.push_str(&format!("词{i}\tz\t{}\n", i % 10));
    }
    let d = decoder(&rows);
    for (input, ends) in [("ixan", vec![4]), ("ix'an", vec![2, 4])] {
        let hit = d
            .decode(input)
            .into_iter()
            .find(|c| c.text == "西安")
            .unwrap();
        assert_eq!(hit.source, CandidateSource::Transposition { at: 0, ends });
    }
}

#[test]
fn transposition_is_bounded_and_cached_results_match() {
    let rows: String = (0..100)
        .map(|i| format!("词{i}\ta n\t{}\n", 100 - i))
        .collect();
    let d = decoder(&rows);
    let swaps = |cs: Vec<Candidate>| {
        cs.iter()
            .filter(|c| matches!(c.source, CandidateSource::Transposition { .. }))
            .count()
    };
    assert_eq!(swaps(d.decode("na")), CORRECTION_LIMIT);
    assert_eq!(swaps(d.decode(&format!("na{}", "q".repeat(23)))), 0);
    let mut cache = DecodeCache::default();
    for raw in ["n", "na", "naq", "na'", "na", "", "na"] {
        assert_eq!(
            d.decode_cached(raw, &mut cache).unwrap_or_default(),
            d.decode(raw),
            "{raw}"
        );
    }
}

#[test]
fn neighbor_raw_offsets_boundaries_and_cache() {
    let d = decoder("你好\tni hao\t100\n你\tni\t90\n");
    let score = exact_score(&d, "nihao", "你好");
    for (raw, consumed) in [("nohao", 5), ("no'haoq", 6), ("nohao'", 6), ("nohaoq", 5)] {
        let cs = d.decode(raw);
        let hit = cs
            .iter()
            .find(|c| c.text == "你好" && c.consumed == consumed)
            .unwrap();
        assert_eq!(
            hit.source,
            CandidateSource::NeighborSubstitution {
                at: 1,
                to: b'i',
                ends: vec![2, 5]
            }
        );
        assert_eq!(hit.score.to_bits(), score);
        let prior = ordinary(&d, raw);
        assert_eq!(&cs[..prior.len()], prior);
    }
    for raw in ["n'ohao", "noh'ao"] {
        assert!(d.decode(raw).iter().all(|c| c.text != "你好"), "{raw}");
    }
    assert_eq!(d.decode("Nohao"), d.decode("nohao"));
    let long = format!("nohao{}", "q".repeat(20));
    assert!(d.decode(&long).iter().all(|c| !c.source.is_correction()));
    let mut cache = DecodeCache::default();
    for raw in [
        "n", "no", "noh", "nohao", "no'haoq", "noha", "nihao", "", "nohao",
    ] {
        assert_eq!(
            d.decode_cached(raw, &mut cache).unwrap_or_default(),
            d.decode(raw),
            "{raw}"
        );
    }
}
#[test]
fn neighbor_budget_and_existing_tuple_priority() {
    let rows: String = (0..100)
        .map(|i| format!("词{i}\tni hao\t{}\n", 100 - i))
        .collect();
    let corrections = decoder(&rows)
        .decode("nohao")
        .into_iter()
        .filter(|c| c.source.is_correction())
        .count();
    assert_eq!(corrections, CORRECTION_LIMIT);
    let cs = decoder("同文\tno hao\t1\n同文\tni hao\t1000\n").decode("nohao");
    let hits: Vec<_> = cs
        .iter()
        .filter(|c| c.text == "同文" && c.consumed == 5)
        .collect();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].source, CandidateSource::ExactDictionary);
    let rows = (0..8)
        .map(|i| format!("换位{i}\ta n\t{}\n", 100 - i))
        .collect::<String>()
        + "邻键\tma\t100000\n";
    let cs = decoder(&rows).decode("na");
    assert_eq!(
        cs.iter()
            .filter(|c| matches!(c.source, CandidateSource::Transposition { .. }))
            .count(),
        CORRECTION_LIMIT
    );
    assert!(
        cs.iter()
            .all(|c| !matches!(c.source, CandidateSource::NeighborSubstitution { .. }))
    );
}

#[test]
fn missing_offsets_slots_boundaries_and_prior_tuple_precedence() {
    let d = decoder("你好\tni hao\t100\n你火\tni huo\t90\n");
    for (raw, text, consumed) in [
        ("ihao", "你好", 4),
        ("n'hao", "你好", 5),
        ("ni'ao", "你好", 5),
        ("niho", "你火", 4),
        ("n'haoq", "你好", 5),
        ("n'hao'", "你好", 6),
        ("niha'", "你好", 5),
    ] {
        let prior = before_missing(&d, raw);
        let cs = d.decode(raw);
        assert_eq!(&cs[..prior.len()], prior);
        let hit = cs
            .iter()
            .find(|c| c.text == text && c.consumed == consumed)
            .unwrap_or_else(|| panic!("{raw}: {cs:?}"));
        if let Some(old) = prior
            .iter()
            .find(|c| c.text == text && c.consumed == consumed)
        {
            assert_eq!(hit, old, "existing tuple wins: {raw}");
            continue;
        }
        let CandidateSource::MissingLetter { at, to, ends } = &hit.source else {
            panic!("{raw}: {hit:?}")
        };
        assert!(*at < consumed);
        let mut corrected = raw[..consumed].to_owned();
        corrected.insert(*at, char::from(*to));
        let corrected = scan_input(&corrected).unwrap();
        assert!(
            d.dictionary.exact(&corrected.key).any(|e| e.text == text
                && e.ends == ends
                && allowed(&e, 0, corrected.key.len(), &corrected.boundaries)),
            "{raw}"
        );
    }
    for (raw, valid) in [("ni'hao", true), ("n'ihao", false), ("nih'ao", false)] {
        let input = scan_input(raw).unwrap();
        assert_eq!(
            d.dictionary
                .exact(&input.key)
                .any(|e| e.text == "你好" && allowed(&e, 0, input.key.len(), &input.boundaries)),
            valid,
            "{raw}"
        );
    }
    for raw in ["niha", "nihaq"] {
        let cs = d.decode(raw);
        let hits: Vec<_> = cs
            .iter()
            .filter(|c| c.text == "你好" && c.consumed == 4)
            .collect();
        assert_eq!(hits.len(), 1, "{raw}");
        assert_eq!(
            hits[0].source,
            CandidateSource::Completion,
            "completion cannot be strict conversion: {raw}"
        );
    }
    let hit = d
        .decode("niha'")
        .into_iter()
        .find(|c| c.text == "你好" && c.consumed == 5)
        .unwrap();
    assert_eq!(
        hit.source,
        CandidateSource::MissingLetter {
            at: 4,
            to: b'o',
            ends: vec![2, 5]
        }
    );
}
#[test]
fn missing_priority_full_input_duplicate_gap_budget_and_cache() {
    // Early p=0 produces a short prefix before later p=3 rescues the full raw.
    let mut rows: String = (0..12)
        .map(|i| format!("短{i}\ta i\t{}\n", 100 - i))
        .collect();
    rows.push_str("全\ti h a x o\t10\n");
    let cs = decoder(&rows).decode("ihao");
    assert!(cs.iter().any(|c| c.text == "全" && c.consumed == 4));
    let added = cs.iter().filter(|c| {
        matches!(
            c.source,
            CandidateSource::MissingLetter { .. } | CandidateSource::Completion
        )
    });
    assert!(added.count() <= CORRECTION_LIMIT);
    let mut cs = Vec::new();
    decoder("重复\ta a\t10\n").append_missing_letters(&scan_input("a").unwrap(), &mut cs, 8);
    let hits: Vec<_> = cs
        .iter()
        .filter(|c| c.text == "重复" && c.consumed == 1)
        .collect();
    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0].source,
        CandidateSource::MissingLetter {
            at: 0,
            to: b'a',
            ends: vec![1, 2]
        }
    );
    let d = decoder("长\ta b c d e f g h i j k l m n o p q r s t u v w x y\t1\n");
    let raw = "bcdefghijklmnopqrstuvwxy";
    assert_eq!(raw.len(), MAX_CORRECTION_BYTES);
    assert!(d.decode(raw).iter().any(|c| c.text == "长"
        && c.consumed == 24
        && matches!(
            c.source,
            CandidateSource::MissingLetter {
                at: 0,
                to: b'a',
                ..
            }
        )));
    assert!(
        d.decode(&format!("{raw}z"))
            .iter()
            .all(|c| !matches!(c.source, CandidateSource::MissingLetter { .. }))
    );
    let d = decoder("你好\tni hao\t100\n你火\tni huo\t90\n");
    assert_eq!(d.decode("Ihao"), d.decode("ihao"));
    let mut cache = DecodeCache::default();
    for raw in [
        "i", "ih", "ihao", "iha", "niho", "nihoq", "ni'ho", "niha'", "", "ihao",
    ] {
        assert_eq!(
            d.decode_cached(raw, &mut cache).unwrap_or_default(),
            d.decode(raw),
            "{raw}"
        );
    }
}
#[test]
fn missing_same_consumption_uses_score_before_insertion_letter() {
    // Both insertions consume the same raw prefix. Swap their frequencies to
    // show that selection follows static score rather than letter traversal.
    for (early, late, expected) in [(10, 1000, ["后", "先"]), (1000, 10, ["先", "后"])] {
        let d = decoder(&format!("先\ta b c\t{early}\n后\tz b c\t{late}\n"));
        for limit in [1, 2] {
            let mut cs = Vec::new();
            d.append_missing_letters(&scan_input("bc").unwrap(), &mut cs, limit);
            assert_eq!(
                cs.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(),
                expected[..limit]
            );
            assert!(cs.iter().all(|c| c.consumed == 2
                && matches!(c.source, CandidateSource::MissingLetter { at: 0, .. })));
        }
    }
}
#[test]
#[ignore = "requires downloaded full dictionary assets"]
fn real_dictionary_corrections() {
    let d = Decoder::new(Dictionary::load_dir("data/dictionaries", None).unwrap());
    for (raw, consumed) in [("nohao", 5), ("no'haoq", 6)] {
        let hit = d
            .decode(raw)
            .into_iter()
            .find(|c| c.text == "你好" && c.consumed == consumed)
            .unwrap();
        assert_eq!(
            hit.source,
            CandidateSource::NeighborSubstitution {
                at: 1,
                to: b'i',
                ends: vec![2, 5]
            }
        );
    }
    let cs = d.decode("ihao");
    assert!(
        cs.iter()
            .any(|c| matches!(c.source, CandidateSource::MissingLetter { .. }) && c.consumed == 4),
        "{cs:?}"
    );
    let prior = before_missing(&d, "niho");
    assert_eq!(
        prior.iter().filter(|c| c.source.is_correction()).count(),
        CORRECTION_LIMIT
    );
    assert_eq!(
        d.decode("niho"),
        prior,
        "real neighbor bucket already owns all eight correction slots"
    );
}

#[test]
fn explicit_boundaries_precede_crowded_longer_partials_without_changing_full() {
    let raw = "ab'cdef";
    let input = scan_input(raw).unwrap();
    let full = states("full", FULL_LIMIT);
    let mut beams: Vec<Vec<State>> = (0..=input.key.len()).map(|_| Vec::new()).collect();
    beams[5] = states("long", CANDIDATE_LIMIT);
    beams[2] = states("boundary", 2);
    let menu = assemble_picks(&full, &beams, &[], &input);
    assert_eq!(menu.len(), CANDIDATE_LIMIT);
    let expected: Vec<_> = full
        .iter()
        .map(|s| Candidate {
            text: s.text.clone(),
            consumed: raw.len(),
            score: s.score,
            source: if s.completion {
                CandidateSource::Completion
            } else {
                CandidateSource::ExactDictionary
            },
        })
        .collect();
    assert_eq!(bits(&menu[..FULL_LIMIT]), bits(&expected));
    assert_eq!(menu[FULL_LIMIT].text, "boundary00");
    assert_eq!(menu[FULL_LIMIT + 1].text, "boundary01");
    assert_eq!(menu[FULL_LIMIT].consumed, 3);
    assert_eq!(menu[FULL_LIMIT].score.to_bits(), 100.0f32.to_bits());
    assert!(
        menu[FULL_LIMIT + 2..]
            .iter()
            .all(|c| c.text.starts_with("long"))
    );
    // Without a delimiter, the same beams keep longest-first order.
    let menu = assemble_picks(&full, &beams, &[], &scan_input("abcdef").unwrap());
    assert!(
        menu[FULL_LIMIT..]
            .iter()
            .all(|c| c.text.starts_with("long"))
    );
}
#[test]
fn multiple_boundaries_share_one_category_and_tail_apostrophe_is_full() {
    let input = scan_input("ab'cd'ef").unwrap();
    let mut beams: Vec<Vec<State>> = (0..=input.key.len()).map(|_| Vec::new()).collect();
    beams[2] = states("early", 2);
    beams[4] = states("later", 2);
    beams[5] = states("long", 12);
    let menu = assemble_picks(&states("full", 1), &beams, &[], &input);
    assert_eq!(
        menu.iter()
            .take(5)
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>(),
        ["full00", "later00", "later01", "early00", "early01"]
    );
    let tail = decoder("前\tab\t10\n后\tcd\t10\n").decode("ab'");
    assert!(tail.iter().any(|c| c.text == "前"
        && c.consumed == 3
        && c.source == CandidateSource::ExactDictionary));
}
#[test]
fn cached_boundary_insert_delete_and_append_equal_fresh_tuples() {
    let d = decoder("前\tni\t10\n后\thao\t10\n中\tshi\t10\n");
    let mut cache = DecodeCache::default();
    for raw in [
        "n",
        "ni",
        "ni'",
        "ni'h",
        "ni'ha",
        "ni'hao",
        "ni'hao'",
        "ni'hao'shi",
        "ni'hao'sh",
        "ni'hao",
        "nihao",
        "ni'hao",
        "ni''hao",
        "ni'hao",
        "nihao'",
        "nihao",
        "",
    ] {
        assert_eq!(
            bits(&d.decode_cached(raw, &mut cache).unwrap_or_default()),
            bits(&d.decode(raw)),
            "{raw}"
        );
    }
}

#[test]
#[ignore = "requires downloaded full dictionary assets"]
fn extended_characters_only_expand_explicit_browsing() {
    let d = Decoder::new(Dictionary::load_dir("data/dictionaries", None).unwrap());
    for (raw, consumed) in [("da", 2), ("Da'ren", 3)] {
        let hot = d.decode(raw);
        assert!(!hot.iter().any(|c| c.text.contains('龘')));
        let mut menu = hot.clone();
        d.browse(raw, &mut menu);
        assert_eq!(&menu[..hot.len()], hot);
        for ch in ["大", "龘"] {
            assert_eq!(
                menu.iter()
                    .filter(|c| c.text == ch
                        && c.consumed == consumed
                        && c.source == CandidateSource::ExactDictionary)
                    .count(),
                1
            );
        }
        let len = menu.len();
        d.browse(raw, &mut menu);
        assert_eq!(menu.len(), len);
    }
    for raw in ["d", "daren"] {
        let mut menu = d.decode(raw);
        d.browse(raw, &mut menu);
        assert!(!menu.iter().any(|c| c.text.contains('龘')));
    }
}

#[test]
fn single_syllable_characters_are_all_browsable() {
    let chars: Vec<String> = (0..70)
        .map(|i| char::from_u32(0x4e00 + i).unwrap().to_string())
        .collect();
    let mut rows: String = chars
        .iter()
        .enumerate()
        .map(|(i, ch)| format!("{ch}\tji\t{}\n", 1000 - i))
        .collect();
    // One character can have both an exact reading and a longer reading.
    let tail = &chars[69];
    rows.push_str(&format!("{tail}\tjia\t1e30\n"));
    rows.push_str("吕\tv\t10\n词组\tji\t10\n对\tj i\t10\n成\tcheng\t10\n仙\txian\t10\n西\txi\t10\n安\tan\t10\n");
    let d = Arc::new(decoder(&rows));
    for (raw, consumed) in [("ji", 2), ("ji'", 3), ("ji'cheng", 3)] {
        let menu = d.decode(raw);
        assert!(menu.len() > SPAN_ENTRIES, "{raw}");
        for entry in d.dictionary.exact("ji").filter(|e| e.ends.len() == 1) {
            if entry.text.chars().count() != 1 {
                assert!(menu.iter().all(|c| c.text != entry.text), "{raw}");
                continue;
            }
            // An earlier non-Completion tuple wins, such as the tail's missing-letter
            // "jia'" for "ji'"; browsed characters keep their static score.
            let hit = menu
                .iter()
                .find(|c| {
                    c.text == entry.text
                        && c.consumed == consumed
                        && c.source != CandidateSource::Completion
                })
                .unwrap_or_else(|| panic!("{raw} {}", entry.text));
            if hit.source == CandidateSource::ExactDictionary {
                let score = extended_score(0.0, entry.prior(), false);
                assert_eq!(hit.score.to_bits(), score.to_bits(), "{raw} {}", entry.text);
            }
        }
    }
    assert!(
        d.decode("ji")
            .iter()
            .any(|c| c.text == *tail && c.source == CandidateSource::Completion)
    );
    let split = d.decode("xi'an");
    assert!(!split.iter().any(|c| c.text == "仙" && c.consumed == 5));
    assert!(split.iter().any(|c| c.text == "西"
        && c.consumed == 3
        && c.source == CandidateSource::ExactDictionary));
    assert!(d.decode("v").iter().any(|c| c.text == "吕"
        && c.consumed == 1
        && c.source == CandidateSource::ExactDictionary));
    let mut cache = DecodeCache::default();
    for raw in [
        "j", "ji", "ji'", "ji'cheng", "j'i", "jia", "v", "xi'an", "ji", "", "ji'",
    ] {
        assert_eq!(
            bits(&d.decode_cached(raw, &mut cache).unwrap_or_default()),
            bits(&d.decode(raw)),
            "{raw}"
        );
    }

    // A browsed first syllable keeps the remainder and learns only its raw reading.
    let learned = chars[68].clone();
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(d, Some(learning.clone()));
    session.insert("jicheng").unwrap();
    session.move_cursor(-5);
    session.insert("'").unwrap();
    assert_eq!(session.input(), "ji'cheng");
    let index = session
        .candidates()
        .iter()
        .position(|c| c.text == learned && c.source == CandidateSource::ExactDictionary)
        .unwrap();
    let selected = session.candidates()[index].clone();
    assert_eq!(session.select(index), Some(learned.clone()));
    assert_eq!(selected.consumed, 3);
    assert_eq!(session.input(), "cheng");
    assert_eq!(session.cursor(), 0);
    assert_eq!(learning.counts("ji'", std::slice::from_ref(&selected)), [1]);
    let mut normalized = selected;
    normalized.consumed = 2;
    assert_eq!(learning.counts("ji", &[normalized]), [0]);
    session.reset();
    session.insert("ji'").unwrap();
    assert!(
        session
            .candidates()
            .iter()
            .any(|c| c.text == learned && c.source == CandidateSource::User)
    );
}
