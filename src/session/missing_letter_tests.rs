use super::*;
use crate::Dictionary;
use std::io::Cursor;
fn session() -> Session {
    Session::new(
        Arc::new(Decoder::new(
            Dictionary::from_rime_reader(Cursor::new(
                "...\n你好\tni hao\t100000\n您好\tni hao\t9000\n拟好\ti hao\t1\n你火\tni huo\t90\n",
            ))
            .unwrap(),
        )),
        Some(Arc::new(Learning::new(false))),
    )
}
#[test]
fn missing_identity_ranking_stale_partial_selection_and_raw_learning() {
    let mut s = session();
    s.insert("ihao").unwrap();
    let before = s.snapshot();
    assert_eq!(s.candidates[0].text, "拟好");
    let i = s
        .candidates
        .iter()
        .position(|c| c.text == "你好" && matches!(c.source, CandidateSource::MissingLetter { .. }))
        .unwrap();

    assert!(
        s.apply_candidates(
            before.revision,
            s.candidates().to_vec(),
            &crate::model::Promotion::for_test(Some(i), &[])
        )
        .is_some()
    );
    assert_eq!(s.candidates[0].text, "拟好");
    for (a, b) in before.candidates.iter().zip(&s.candidates) {
        if a.consumed < 4
            || matches!(
                a.source,
                CandidateSource::Completion | CandidateSource::User
            )
        {
            assert_eq!(a, b);
        }
    }
    s.insert("q").unwrap();
    assert!(
        s.apply_candidates(
            before.revision,
            s.candidates().to_vec(),
            &crate::model::Promotion::for_test(Some(0), &[])
        )
        .is_none()
    );
    let i = s
        .candidates
        .iter()
        .position(|c| {
            c.text == "你好"
                && c.consumed == 4
                && matches!(c.source, CandidateSource::MissingLetter { .. })
        })
        .unwrap();
    assert_eq!(s.select(i).as_deref(), Some("你好"));
    assert_eq!(s.input(), "q");
    s.reset();
    s.insert("ihao").unwrap();
    assert_eq!(s.candidates[0].text, "你好");
    assert_eq!(s.candidates[0].source, CandidateSource::User);
    let before = s.snapshot();
    let index = s
        .candidates
        .iter()
        .position(|c| {
            c.consumed == 4
                && c.source != CandidateSource::User
                && c.source != CandidateSource::Completion
        })
        .unwrap();
    assert!(
        s.apply_candidates(
            before.revision,
            s.candidates().to_vec(),
            &crate::model::Promotion::for_test(Some(index), &[])
        )
        .is_some()
    );
    assert_eq!(s.candidates[0], before.candidates[0]);
    s.reset();
    s.insert("nihao").unwrap();
    assert_ne!(s.candidates[0].source, CandidateSource::User);
    s.reset();
    s.insert("n'haoq").unwrap();
    let i = s
        .candidates
        .iter()
        .position(|c| c.text == "你好" && c.consumed == 5)
        .unwrap();
    assert_eq!(s.select(i).as_deref(), Some("你好"));
    assert_eq!(s.input(), "q");
    s.reset();
    s.insert("n'hao").unwrap();
    assert_eq!(s.candidates[0].text, "你好");
    assert_eq!(s.candidates[0].source, CandidateSource::User);
}
#[test]
fn missing_tail_prediction_is_completion_and_never_learned() {
    let mut s = session();
    s.insert("niha").unwrap();
    let i = s
        .candidates
        .iter()
        .position(|c| c.text == "你好" && c.consumed == 4)
        .unwrap();
    assert_eq!(s.candidates[i].source, CandidateSource::Completion);
    assert_eq!(s.learning.as_ref().unwrap().revision(), 0);
    assert_eq!(s.select(i).as_deref(), Some("你好"));
    assert_eq!(s.learning.as_ref().unwrap().revision(), 0);
    s.reset();
    s.insert("niha'").unwrap();
    let i = s
        .candidates
        .iter()
        .position(|c| c.text == "你好" && c.consumed == 5)
        .unwrap();
    assert_eq!(
        s.candidates[i].source,
        CandidateSource::MissingLetter {
            at: 4,
            to: b'o',
            ends: vec![2, 5]
        }
    );
    assert_eq!(s.select(i).as_deref(), Some("你好"));
    assert_eq!(s.learning.as_ref().unwrap().revision(), 1);
    s.insert("niha'").unwrap();
    assert_eq!(s.candidates[0].source, CandidateSource::User);
}
