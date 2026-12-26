use super::*;
use crate::Dictionary;
use std::io::Cursor;

fn decoder() -> Arc<Decoder> {
    Arc::new(Decoder::new(
        Dictionary::from_rime_reader(Cursor::new(
            "...\n你\tni\t10\n年\tnian\t99\n好\thao\t10\n你好\tni hao\t99\n",
        ))
        .unwrap(),
    ))
}
fn assert_fresh(session: &Session) {
    let mut fresh = Session::new(session.decoder.clone(), session.learning.clone());
    fresh.insert(session.input()).unwrap();
    assert_eq!(session.candidates().len(), fresh.candidates().len());
    for (a, b) in session.candidates().iter().zip(fresh.candidates()) {
        assert_eq!(
            (&a.text, a.consumed, a.source.clone(), a.score.to_bits()),
            (&b.text, b.consumed, b.source.clone(), b.score.to_bits())
        );
    }
}
fn choose(session: &mut Session, text: &str, consumed: usize) {
    let index = session
        .candidates()
        .iter()
        .position(|c| c.text == text && c.consumed == consumed)
        .unwrap();
    assert_eq!(session.select(index).as_deref(), Some(text));
}

fn count(learning: &Learning, input: &str, text: &str) -> u32 {
    learning.counts(
        input,
        &[Candidate {
            text: text.into(),
            consumed: input.len(),
            source: CandidateSource::Composed,
            score: 0.0,
        }],
    )[0]
}

#[test]
fn consecutive_partial_choices_remember_the_complete_raw_input_once() {
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(decoder(), Some(learning.clone()));
    session.insert("Ni'Hao").unwrap();
    choose(&mut session, "你", 3);
    assert_eq!(count(&learning, "Ni'Hao", "你好"), 0);
    choose(&mut session, "好", 3);
    assert_eq!(count(&learning, "Ni'Hao", "你好"), 1);
    assert_eq!(count(&learning, "Ni'", "你"), 1);
    assert_eq!(count(&learning, "Hao", "好"), 1);
    assert_eq!(count(&learning, "ni'hao", "你好"), 0);

    session.insert("ni'haoni").unwrap();
    choose(&mut session, "你", 3);
    choose(&mut session, "好", 3);
    assert_eq!(count(&learning, "ni'haoni", "你好你"), 0);
    choose(&mut session, "你", 2);
    assert_eq!(count(&learning, "ni'haoni", "你好你"), 1);

    session.insert("nihao").unwrap();
    choose(&mut session, "你好", 5);
    assert_eq!(count(&learning, "nihao", "你好"), 1);
}

#[test]
fn unchanged_context_invalid_edits_cursor_and_candidate_order_keep_the_selection_chain() {
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(decoder(), Some(learning.clone()));
    session.set_context(&"文".repeat(64));
    session.insert("nihao").unwrap();
    choose(&mut session, "你", 2);
    let effective = session.context().to_owned();
    assert!(!session.set_context(&format!("旧文{effective}")));
    assert!(session.insert("中").is_err());
    session.insert("").unwrap();
    session.move_cursor(-100);
    assert!(!session.backspace());
    session.move_cursor(100);
    assert!(!session.delete_forward());
    session.move_cursor(-1);
    let snapshot = session.snapshot();
    assert!(
        session
            .apply_candidates(
                snapshot.revision,
                snapshot.candidates,
                &crate::model::Promotion::for_test(Some(0), &[])
            )
            .is_some()
    );
    choose(&mut session, "好", 3);
    assert_eq!(count(&learning, "nihao", "你好"), 1);
}

#[test]
fn edits_external_context_reset_enter_and_completion_interrupt_segmented_learning() {
    let decoder = Arc::new(Decoder::new(
        Dictionary::from_rime_reader(Cursor::new(
            "...\n你\tni\t100\n好\thao\t100\n哈\tha\t100\n奥\tao\t100\n年\tnian\t100\n",
        ))
        .unwrap(),
    ));
    for action in ["insert", "backspace", "delete", "context", "reset", "enter"] {
        let learning = Arc::new(Learning::new(false));
        let mut session = Session::new(decoder.clone(), Some(learning.clone()));
        session.insert("nihao").unwrap();
        choose(&mut session, "你", 2);
        let (raw, text, consumed) = match action {
            "insert" => {
                session.insert("ni").unwrap();
                ("nihaoni", "好你", 5)
            }
            "backspace" => {
                assert!(session.backspace());
                ("niha", "哈", 2)
            }
            "delete" => {
                session.move_cursor(-3);
                assert!(session.delete_forward());
                ("niao", "奥", 2)
            }
            "context" => {
                assert!(session.set_context("外部前文"));
                ("nihao", "好", 3)
            }
            "reset" => {
                session.reset();
                session.insert("hao").unwrap();
                ("nihao", "好", 3)
            }
            "enter" => {
                assert_eq!(session.commit_raw().as_deref(), Some("hao"));
                session.insert("hao").unwrap();
                ("nihao", "好", 3)
            }
            _ => unreachable!(),
        };
        choose(&mut session, text, consumed);
        assert_eq!(count(&learning, raw, &format!("你{text}")), 0, "{action}");
    }
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(decoder, Some(learning.clone()));
    session.insert("ni'ni").unwrap();
    choose(&mut session, "你", 3);
    choose(&mut session, "年", 2);
    assert_eq!(count(&learning, "ni'ni", "你年"), 0);
    assert_eq!(count(&learning, "ni", "年"), 0);
    session.insert("hao").unwrap();
    choose(&mut session, "好", 3);
    assert_eq!(count(&learning, "ni'hao", "你好"), 0);
}

#[test]
fn ordinary_complete_conversions_precede_completion_without_changing_candidates() {
    let completion = Candidate {
        text: "你好啊".into(),
        consumed: 5,
        source: CandidateSource::Completion,
        score: 100.0,
    };
    let exact = Candidate {
        text: "你好".into(),
        consumed: 5,
        source: CandidateSource::ExactDictionary,
        score: -100.0,
    };
    let composed = Candidate {
        text: "拟好".into(),
        consumed: 5,
        source: CandidateSource::Composed,
        score: -90.0,
    };
    assert_eq!(
        rank_candidates(
            "nihao",
            None,
            vec![completion.clone(), exact.clone(), composed.clone()]
        ),
        [composed, exact, completion]
    );
}

#[test]
fn completion_and_correction_alone_keep_their_score_order() {
    let completion = Candidate {
        text: "农业".into(),
        consumed: 2,
        source: CandidateSource::Completion,
        score: 100.0,
    };
    let mut correction = Candidate {
        text: "你".into(),
        consumed: 2,
        source: CandidateSource::NeighborSubstitution {
            at: 1,
            to: b'i',
            ends: vec![2],
        },
        score: 90.0,
    };
    assert_eq!(
        rank_candidates("no", None, vec![correction.clone(), completion.clone()]),
        [completion.clone(), correction.clone()]
    );
    correction.score = 110.0;
    assert_eq!(
        rank_candidates("no", None, vec![completion.clone(), correction.clone()]),
        [correction, completion]
    );
}

#[test]
fn feedback_follows_original_scored_indices_and_expires_with_the_menu() {
    let decoder = Arc::new(Decoder::new(
        Dictionary::from_rime_reader(Cursor::new("...\n你\tni\t100\n泥\tni\t90\n拟\tni\t80\n"))
            .unwrap(),
    ));
    let mut session = Session::new(decoder, Some(Arc::new(Learning::new(true))));
    session.insert("ni").unwrap();
    let snapshot = session.snapshot();
    let mut promotion = Promotion::for_test(Some(2), &[2, 0, 1]);
    promotion.feedback = true;
    promotion.scores = (0..3)
        .map(|index| crate::model::CandidateScore {
            index,
            language: -(index as f32 + 1.0),
            dictionary: 0.0,
            recency: 0.0,
            personal: 0.0,
            count: 0,
            frequency: 0.0,
            total: 0.0,
        })
        .collect();
    let original = snapshot.candidates.clone();
    assert!(
        session
            .apply_candidates(snapshot.revision, snapshot.candidates, &promotion)
            .is_some()
    );
    for &(index, language) in session.feedback.as_ref().unwrap() {
        let original_index = (-language - 1.0) as usize;
        assert_eq!(session.candidates[index], original[original_index]);
    }
    session.set_context("另一段前文");
    assert!(session.feedback.is_none());
    assert!(
        session
            .apply_candidates(snapshot.revision, original, &promotion)
            .is_none()
    );
    assert!(session.feedback.is_none());
}

#[test]
fn scored_tail_moves_only_scored_complete_slots_and_keeps_the_leader() {
    let mut session = Session::new(decoder(), None);
    session.insert("ni").unwrap();
    session.set_context("请问");
    let mut candidates = Vec::new();
    for (text, consumed, source) in [
        ("你", 2, CandidateSource::ExactDictionary),
        ("泥", 2, CandidateSource::Composed),
        ("你好", 2, CandidateSource::Completion),
        ("拟", 2, CandidateSource::Composed),
        ("腻", 2, CandidateSource::ExactDictionary),
        ("尼", 2, CandidateSource::Composed),
        ("年", 1, CandidateSource::ExactDictionary),
    ] {
        candidates.push(Candidate {
            text: text.into(),
            consumed,
            source,
            score: -(candidates.len() as f32),
        });
    }
    let original = candidates.clone();
    let revision = session.revision();
    let cursor = session.cursor();
    // The highest score is below the existing promotion threshold, so the
    // leader remains fixed while the remaining scored alternatives move.
    assert!(
        session
            .apply_candidates(
                revision,
                candidates,
                &crate::model::Promotion::for_test(None, &[5, 0, 3, 1])
            )
            .is_some()
    );
    assert_eq!(
        session
            .candidates()
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>(),
        ["你", "尼", "你好", "拟", "腻", "泥", "年"]
    );
    assert_eq!(
        (
            session.input(),
            session.context(),
            session.cursor(),
            session.revision()
        ),
        ("ni", "请问", cursor, revision)
    );
    for candidate in session.candidates() {
        let before = original
            .iter()
            .find(|before| before.text == candidate.text)
            .unwrap();
        assert_eq!(
            (
                candidate.consumed,
                &candidate.source,
                candidate.score.to_bits()
            ),
            (before.consumed, &before.source, before.score.to_bits())
        );
    }
    session.insert("x").unwrap();
    let current = session.snapshot();
    assert!(
        session
            .apply_candidates(
                revision,
                original,
                &crate::model::Promotion::for_test(Some(usize::MAX), &[usize::MAX])
            )
            .is_none()
    );
    assert_eq!(session.candidates(), current.candidates);
}

#[test]
fn scored_tail_follows_primary_correction_and_personal_protection() {
    for contextual in [false, true] {
        let mut session = Session::new(decoder(), Some(Arc::new(Learning::new(contextual))));
        session.insert("ni").unwrap();
        let candidates: Vec<_> = [
            ("你", 2, CandidateSource::ExactDictionary),
            ("泥", 2, CandidateSource::Composed),
            ("你好", 2, CandidateSource::Completion),
            ("拟", 2, CandidateSource::Composed),
            ("腻", 2, CandidateSource::ExactDictionary),
            ("尼", 2, CandidateSource::Composed),
            ("年", 1, CandidateSource::ExactDictionary),
            (
                "呢",
                2,
                CandidateSource::NeighborSubstitution {
                    at: 1,
                    to: b'e',
                    ends: vec![2],
                },
            ),
            ("匿", 2, CandidateSource::User),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, (text, consumed, source))| Candidate {
            text: text.into(),
            consumed,
            source,
            score: -(index as f32),
        })
        .collect();
        let expected = if contextual {
            ["尼", "匿", "你好", "拟", "泥", "腻", "年", "呢", "你"]
        } else {
            ["尼", "拟", "你好", "泥", "你", "腻", "年", "呢", "匿"]
        };
        assert!(
            session
                .apply_candidates(
                    session.revision(),
                    candidates,
                    &crate::model::Promotion::for_test(Some(5), &[8, 5, 3, 1, 0])
                )
                .is_some()
        );
        assert_eq!(
            session
                .candidates()
                .iter()
                .map(|c| c.text.as_str())
                .collect::<Vec<_>>(),
            expected,
            "contextual={contextual}"
        );
    }
}
#[test]
fn refined_menu_preserves_existing_paths_and_learns_the_selected_conversion() {
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(decoder(), Some(learning.clone()));
    session.insert("nihao").unwrap();
    session.set_context("请先");
    let mut snapshot = session.snapshot();
    let existing = snapshot.candidates[0].clone();
    let mut duplicate = existing.clone();
    duplicate.source = CandidateSource::Composed;
    duplicate.score = -99.0;
    let added = Candidate {
        text: "拟好".into(),
        consumed: 5,
        source: CandidateSource::Composed,
        score: -4.0,
    };
    let mut completion = added.clone();
    completion.source = CandidateSource::Completion;
    snapshot.candidates.push(completion);
    let included = snapshot.include_candidates(&[duplicate, added.clone()]);
    assert_eq!(snapshot.candidates[included[0]], existing);
    assert_eq!(snapshot.candidates[included[1]], added);
    assert_eq!(
        snapshot
            .candidates
            .iter()
            .filter(|c| c.text == "拟好")
            .count(),
        1
    );
    let revision = session.revision();
    let cursor = session.cursor();
    assert!(
        session
            .apply_candidates(
                revision,
                snapshot.candidates,
                &crate::model::Promotion::for_test(Some(included[1]), &[])
            )
            .is_some()
    );
    assert_eq!((session.input(), session.context()), ("nihao", "请先"));
    assert_eq!((session.revision(), session.cursor()), (revision, cursor));
    assert_eq!(session.select(0).as_deref(), Some("拟好"));
    assert_eq!(learning.counts("nihao", [&added]), vec![1]);
    assert_eq!(session.input(), "");
}

#[test]
fn stale_candidate_set_does_not_replace_the_current_menu() {
    let mut session = Session::new(decoder(), None);
    session.insert("ni").unwrap();
    let snapshot = session.snapshot();
    session.insert("hao").unwrap();
    let current = session.snapshot();
    assert!(
        session
            .apply_candidates(
                snapshot.revision,
                snapshot.candidates,
                &crate::model::Promotion::for_test(Some(0), &[])
            )
            .is_none()
    );
    assert_eq!(session.candidates(), current.candidates);
    assert_eq!(session.revision(), current.revision);
}

#[test]
fn identical_bounded_context_keeps_the_refined_menu_and_revision() {
    let mut session = Session::new(decoder(), None);
    let context = "前".repeat(64);
    assert!(session.set_context(&context));
    session.insert("ni").unwrap();
    let snapshot = session.snapshot();
    let _ = session.apply_candidates(
        snapshot.revision,
        snapshot.candidates,
        &crate::model::Promotion::for_test(Some(1), &[]),
    );
    let ranked = session.snapshot();
    for same in [context.clone(), format!("忽略的旧前文{context}")] {
        assert!(!session.set_context(&same));
        assert_eq!(session.candidates(), ranked.candidates);
        assert_eq!(session.revision(), ranked.revision);
    }
}

#[test]
fn commit_refreshes_input_even_when_the_bounded_context_is_unchanged() {
    let decoder = Arc::new(Decoder::new(
        Dictionary::from_rime_reader(Cursor::new("...\n前\tqian\t100\n")).unwrap(),
    ));
    let mut session = Session::new(decoder, None);
    let context = "前".repeat(64);
    session.set_context(&context);
    session.insert("qian").unwrap();
    let revision = session.revision();
    assert_eq!(session.select(0).as_deref(), Some("前"));
    assert_eq!(session.context(), context);
    assert!(session.input().is_empty());
    assert!(session.candidates().is_empty());
    assert!(session.revision() > revision);
}

#[test]
fn context_updates_drop_old_neural_paths_but_keep_explicit_choices() {
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(decoder(), Some(learning));
    session.insert("nihao").unwrap();
    let candidate = |text: &str| Candidate {
        text: text.into(),
        consumed: 5,
        source: CandidateSource::Composed,
        score: -4.0,
    };
    let mut snapshot = session.snapshot();
    let indices = snapshot.include_candidates(&[candidate("拟好")]);
    let _ = session.apply_candidates(
        snapshot.revision,
        snapshot.candidates,
        &crate::model::Promotion::for_test(Some(indices[0]), &[]),
    );
    assert_eq!(session.select(0).as_deref(), Some("拟好"));
    session.insert("nihao").unwrap();
    let baseline_len = session.candidates().len();
    for (context, text) in [("请先", "倪好"), ("正在", "泥好")] {
        let previous = session.snapshot();
        session.set_context(context);
        assert_eq!(session.candidates().len(), baseline_len);
        assert!(
            session
                .candidates()
                .iter()
                .any(|c| { c.text == "拟好" && c.source == CandidateSource::User })
        );
        assert!(
            session
                .apply_candidates(
                    previous.revision,
                    previous.candidates,
                    &crate::model::Promotion::for_test(None, &[])
                )
                .is_none()
        );
        let mut snapshot = session.snapshot();
        snapshot.include_candidates(&[candidate(text)]);
        assert!(
            session
                .apply_candidates(
                    snapshot.revision,
                    snapshot.candidates,
                    &crate::model::Promotion::for_test(None, &[])
                )
                .is_some()
        );
        assert_eq!(session.candidates().len(), baseline_len + 1);
        assert_eq!((session.input(), session.cursor()), ("nihao", 5));
    }
    assert!(!session.candidates().iter().any(|c| c.text == "倪好"));
    assert!(session.candidates().iter().any(|c| c.text == "泥好"));
}

#[test]
fn completion_selection_commits_raw_consumption_without_learning() {
    let decoder = decoder();
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(decoder.clone(), Some(learning.clone()));
    session.set_context("问");
    session.insert("ni'ha").unwrap();
    session.move_cursor(-1);
    let index = session
        .candidates()
        .iter()
        .position(|c| c.text == "你好" && c.source == CandidateSource::Completion)
        .unwrap();
    let candidate = session.candidates()[index].clone();
    assert_eq!(candidate.consumed, "ni'ha".len());
    let revision = session.revision();
    let learning_revision = learning.revision();
    assert_eq!(
        learning.counts("ni'ha", std::slice::from_ref(&candidate)),
        [0]
    );

    assert_eq!(session.select(index).as_deref(), Some("你好"));
    assert_eq!(session.input(), "");
    assert_eq!(session.cursor(), 0);
    assert_eq!(session.context(), "问你好");
    assert!(session.revision() > revision);
    assert_eq!(learning.revision(), learning_revision);
    assert_eq!(
        learning.counts("ni'ha", std::slice::from_ref(&candidate)),
        [0]
    );

    let mut fresh = Session::new(decoder, Some(learning));
    fresh.insert("ni'ha").unwrap();
    assert!(fresh.candidates().contains(&candidate));
}
#[test]
fn learned_prefix_does_not_leave_an_unconsumed_apostrophe() {
    let decoder = decoder();
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(decoder, Some(learning.clone()));
    session.insert("ni").unwrap();
    let index = session
        .candidates()
        .iter()
        .position(|c| c.text == "你" && c.consumed == 2)
        .unwrap();
    assert_eq!(session.select(index).as_deref(), Some("你"));
    assert_eq!(count(&learning, "ni", "你"), 1);

    session.insert("ni'hao").unwrap();
    assert!(
        !session
            .candidates()
            .iter()
            .any(|c| c.text == "你" && c.consumed == 2)
    );
    let index = session
        .candidates()
        .iter()
        .position(|c| c.text == "你" && c.consumed == 3)
        .unwrap();
    assert_eq!(session.select(index).as_deref(), Some("你"));
    assert_eq!(session.input(), "hao");
    let index = session
        .candidates()
        .iter()
        .position(|c| c.text == "好" && c.consumed == 3)
        .unwrap();
    assert_eq!(session.select(index).as_deref(), Some("好"));
    assert_eq!(session.input(), "");
    assert_eq!(count(&learning, "ni", "你"), 1);
    assert_eq!(count(&learning, "ni'", "你"), 1);
    assert_eq!(count(&learning, "ni'hao", "你好"), 1);
}

#[test]
fn non_completion_partial_selection_learns_only_raw_consumed_prefix() {
    let decoder = decoder();
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(decoder.clone(), Some(learning.clone()));
    session.insert("ni'hao").unwrap();
    let index = session
        .candidates()
        .iter()
        .position(|c| c.text == "你" && c.consumed == 3)
        .unwrap();
    let selected = session.candidates()[index].clone();
    assert_ne!(selected.source, CandidateSource::Completion);
    let revision = learning.revision();
    assert_eq!(session.select(index).as_deref(), Some("你"));
    assert_eq!(session.input(), "hao");
    assert_eq!(session.cursor(), 3);
    assert_eq!(session.context(), "你");
    assert_eq!(learning.revision(), revision + 1);
    assert_eq!(learning.counts("ni'", std::slice::from_ref(&selected)), [1]);
    let mut normalized = selected.clone();
    normalized.consumed = 2;
    assert_eq!(learning.counts("ni", &[normalized]), [0]);
    let mut full = selected;
    full.consumed = 6;
    assert_eq!(learning.counts("ni'hao", &[full]), [0]);

    let mut fresh = Session::new(decoder, Some(learning));
    fresh.insert("ni'").unwrap();
    assert!(
        fresh
            .candidates()
            .iter()
            .any(|c| { c.text == "你" && c.consumed == 3 && c.source == CandidateSource::User })
    );
}
#[test]
fn promotion_preserves_candidate_bits_input_cursor_context_and_revision() {
    let dictionary = Dictionary::from_rime_reader(Cursor::new(
        "...\n你好\tni hao\t99\n拟好\tni hao\t90\n你\tni\t10\n好\thao\t10\n",
    ))
    .unwrap();
    let mut session = Session::new(Arc::new(Decoder::new(dictionary)), None);
    session.insert("nihao").unwrap();
    session.set_context("上下文");
    session.move_cursor(-2);
    let original = session.snapshot();
    let index = original
        .candidates
        .iter()
        .position(|c| {
            c.text == "拟好" && c.consumed == 5 && c.source != CandidateSource::Completion
        })
        .unwrap();
    assert!(index > 0);
    assert!(
        session
            .apply_candidates(
                original.revision,
                session.candidates().to_vec(),
                &crate::model::Promotion::for_test(Some(index), &[])
            )
            .is_some()
    );
    let mut expected = original.candidates.clone();
    expected[..=index].rotate_right(1);
    assert_eq!(session.candidates(), expected);
    for (candidate, expected) in session.candidates().iter().zip(&expected) {
        assert_eq!(candidate.score.to_bits(), expected.score.to_bits());
    }
    assert_eq!(session.revision(), original.revision);
    assert_eq!(session.input(), original.input);
    assert_eq!(session.context(), original.context);
    assert_eq!(session.cursor(), 3);
    assert!(
        session
            .apply_candidates(
                original.revision.wrapping_add(1),
                session.candidates().to_vec(),
                &crate::model::Promotion::for_test(Some(usize::MAX), &[])
            )
            .is_none()
    );
    assert_eq!(session.candidates(), expected);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn current_promotion_with_invalid_index_exposes_internal_violation() {
    let mut session = Session::new(decoder(), None);
    session.insert("ni").unwrap();
    let _ = session.apply_candidates(
        session.revision(),
        session.candidates().to_vec(),
        &crate::model::Promotion::for_test(Some(session.candidates().len()), &[]),
    );
}
#[test]
fn append_edit_selection_and_reset_match_fresh_sessions() {
    let decoder = decoder();
    let learning = Arc::new(Learning::new(false));
    let mut session = Session::new(decoder.clone(), Some(learning));
    for text in ["n", "i", "ha", "o"] {
        session.insert(text).unwrap();
        assert_fresh(&session);
    }
    let previous = session.snapshot();
    session.set_context("上下文");
    assert!(
        session
            .apply_candidates(
                previous.revision,
                session.candidates().to_vec(),
                &crate::model::Promotion::for_test(Some(0), &[])
            )
            .is_none()
    );
    session.move_cursor(-3);
    session.insert("NI").unwrap();
    assert_fresh(&session);
    session.delete_forward();
    assert_fresh(&session);
    session.backspace();
    assert_fresh(&session);
    session.move_cursor(128);
    session.insert("'").unwrap();
    assert_fresh(&session);
    session.insert("an").unwrap();
    assert_fresh(&session);
    session.commit_raw();
    assert_fresh(&session);
    session.reset();
    session.insert("nihao").unwrap();
    let index = session
        .candidates()
        .iter()
        .position(|c| c.text == "你" && c.consumed == 2)
        .unwrap();
    assert_eq!(session.select(index).as_deref(), Some("你"));
    assert_fresh(&session);
    session.reset();
    session.insert("ni").unwrap();
    assert_fresh(&session);
    let mut other = Session::new(decoder, None);
    other.insert("ni").unwrap();
    assert!(
        other
            .candidates()
            .iter()
            .all(|c| c.source != CandidateSource::User)
    );
    let stale = session.snapshot();
    session.reset();
    assert!(
        session
            .apply_candidates(
                stale.revision,
                session.candidates().to_vec(),
                &crate::model::Promotion::for_test(Some(0), &[])
            )
            .is_none()
    );
    assert!(session.candidates().is_empty());
}
#[test]
fn prefix_edits_repeated_letters_case_and_full_clear_boundaries_match_fresh() {
    let d = Arc::new(Decoder::new(
        Dictionary::from_rime_reader(Cursor::new("...\n你\tni\t10\n好\thao\t10\n")).unwrap(),
    ));
    let mut s = Session::new(d, None);
    s.insert("nnnnnnnn").unwrap();
    assert_fresh(&s);
    s.move_cursor(-4);
    s.insert("N").unwrap();
    assert_eq!(s.input(), "nnnnNnnnn");
    assert_fresh(&s);
    s.backspace();
    assert_fresh(&s);
    s.delete_forward();
    assert_fresh(&s);
    s.insert("'").unwrap();
    assert_fresh(&s);
    s.backspace();
    assert_fresh(&s);
    s.insert("h").unwrap();
    assert_fresh(&s);
    s.set_context("上下文");
    assert_fresh(&s);
    let original = s.snapshot();
    assert!(s.insert("中").is_err());
    assert_eq!(s.input(), original.input);
    assert_eq!(s.revision(), original.revision);
    assert_fresh(&s);
    let text = s.input().to_owned();
    assert_eq!(s.commit_raw().as_deref(), Some(text.as_str()));
    assert!(s.input().is_empty());
    assert_fresh(&s);
    s.insert("nihaox").unwrap();
    let index = s
        .candidates()
        .iter()
        .position(|c| c.consumed < s.input().len())
        .unwrap();
    let consumed = s.candidates()[index].consumed;
    let before = s.input().to_owned();
    assert!(s.select(index).is_some());
    assert_eq!(s.input(), &before[consumed..]);
    assert_fresh(&s);
    s.reset();
    assert!(s.context().is_empty());
    assert_fresh(&s);
    s.insert(&"n".repeat(128)).unwrap();
    assert_fresh(&s);
    let revision = s.revision();
    assert!(s.insert("n").is_err());
    assert_eq!(s.revision(), revision);
    assert_fresh(&s);
    s.backspace();
    assert_fresh(&s);
    s.reset();
    assert!(s.input().is_empty());
    assert_fresh(&s);
}
