use super::*;
use crate::Dictionary;
use std::io::Cursor;

fn session() -> Session {
    Session::new(Arc::new(Decoder::new(Dictionary::from_rime_reader(Cursor::new(
            "...\n那\tna\t100\n拿\tna\t90\n安\ta n\t1000000\n按\ta n\t900000\n纳\tnax\t80\n嗯\tn\t70\n",
        )).unwrap())), Some(Arc::new(Learning::new(false))))
}

#[test]
fn transposition_ranking_protects_slots_and_full_candidate_groups() {
    let mut s = session();
    s.insert("na").unwrap();
    assert_eq!(
        s.candidates
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>(),
        ["那", "拿", "安", "按", "纳", "安", "按", "嗯", "那", "拿"]
    );
    assert_eq!(
        s.candidates[5].source,
        CandidateSource::MissingLetter {
            at: 0,
            to: b'a',
            ends: vec![1, 2]
        }
    );
    assert_eq!(
        s.candidates[6].source,
        CandidateSource::MissingLetter {
            at: 0,
            to: b'a',
            ends: vec![1, 2]
        }
    );
    assert!(s.candidates[5..].iter().all(|c| c.consumed == 1));
    assert_eq!(s.candidates[7].source, CandidateSource::ExactDictionary);
    assert!(s.candidates[7].score > s.candidates[8].score);
    assert!(
        s.candidates[8..]
            .iter()
            .all(|c| c.source == CandidateSource::Completion)
    );
    let before = s.snapshot();
    let correction = s
        .candidates
        .iter()
        .position(|c| c.text == "按" && c.consumed == 2)
        .unwrap();
    assert!(
        s.apply_candidates(
            before.revision,
            s.candidates().to_vec(),
            &crate::model::Promotion::for_test(Some(correction), &[])
        )
        .is_some()
    );
    let mut expected = before.candidates;
    expected.swap(2, 3);
    assert_eq!(s.candidates, expected);
    assert_eq!(s.candidates[0].text, "那");
    assert_eq!(s.candidates[1].text, "拿");
    let correction = s
        .candidates
        .iter()
        .position(|c| c.text == "安" && c.consumed == 2)
        .unwrap();
    assert!(
        s.apply_candidates(
            s.revision(),
            s.candidates().to_vec(),
            &crate::model::Promotion::for_test(Some(correction), &[])
        )
        .is_some()
    );
    for learned in [false, true] {
        if learned {
            let i = s.candidates.iter().position(|c| c.text == "安").unwrap();
            assert_eq!(s.select(i).as_deref(), Some("安"));
            s.insert("na").unwrap();
            assert_eq!(s.candidates[0].source, CandidateSource::User);
        }
        let before = s.snapshot();
        let index = s.candidates.iter().position(|c| c.text == "拿").unwrap();
        assert!(
            s.apply_candidates(
                before.revision,
                s.candidates().to_vec(),
                &crate::model::Promotion::for_test(Some(index), &[])
            )
            .is_some()
        );
        let mutable = |c: &Candidate| {
            c.consumed == 2
                && c.source != CandidateSource::User
                && c.source != CandidateSource::Completion
        };
        for (old, new) in before.candidates.iter().zip(&s.candidates) {
            if !mutable(old) {
                assert_eq!(old, new);
            }
        }
        let groups = s
            .candidates
            .iter()
            .filter(|c| mutable(c))
            .map(|c| c.source.is_correction())
            .collect::<Vec<_>>();
        assert!(groups.windows(2).all(|pair| pair[0] <= pair[1]));
        let ordinary = s
            .candidates
            .iter()
            .filter(|c| mutable(c) && !c.source.is_correction())
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ordinary, ["拿", "那"]);
    }
}

#[test]
fn transposition_partial_selection_learning_and_stale_revision() {
    let mut s = session();
    s.insert("na").unwrap();
    let original = s.snapshot();
    s.insert("q").unwrap();
    assert!(
        s.apply_candidates(
            original.revision,
            s.candidates().to_vec(),
            &crate::model::Promotion::for_test(Some(0), &[])
        )
        .is_none()
    );
    let i = s
        .candidates
        .iter()
        .position(|c| c.text == "安" && c.consumed == 2)
        .unwrap();
    assert_eq!(s.select(i).as_deref(), Some("安"));
    assert_eq!(s.input(), "q");
    assert_eq!(s.context(), "安");
    s.reset();
    s.insert("na").unwrap();
    assert_eq!(s.candidates[0].text, "安");
    assert_eq!(s.candidates[0].source, CandidateSource::User);
}
