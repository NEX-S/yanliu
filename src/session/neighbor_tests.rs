use super::*;
use crate::Dictionary;
use std::io::Cursor;
#[test]
fn neighbor_identity_menu_selection_learning_and_revision() {
    let d = Arc::new(Decoder::new(
        Dictionary::from_rime_reader(Cursor::new(
            "...\n你好\tni hao\t100000\n拟好\tno hao\t1\n你\tni\t90\n",
        ))
        .unwrap(),
    ));
    let mut s = Session::new(d, Some(Arc::new(Learning::new(false))));
    s.insert("nohao").unwrap();
    assert_eq!(s.candidates[0].text, "拟好");
    let before = s.snapshot();
    let i = s
        .candidates
        .iter()
        .position(|c| {
            matches!(c.source, CandidateSource::NeighborSubstitution { .. }) && c.text == "你好"
        })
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
    for (old, new) in before.candidates.iter().zip(&s.candidates) {
        if old.consumed < 5
            || matches!(
                old.source,
                CandidateSource::User | CandidateSource::Completion
            )
        {
            assert_eq!(old, new);
        }
    }
    s.reset();
    s.insert("no'haoq").unwrap();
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
        .position(|c| c.text == "你好" && c.consumed == 6)
        .unwrap();
    assert_eq!(s.select(i).as_deref(), Some("你好"));
    assert_eq!(s.input(), "q");
    s.reset();
    s.insert("no'hao").unwrap();
    assert_eq!(s.candidates[0].text, "你好");
    assert_eq!(s.candidates[0].source, CandidateSource::User);
    s.reset();
    s.insert("nihao").unwrap();
    assert_ne!(
        s.candidates[0].source,
        CandidateSource::User,
        "learning uses raw typo, not corrected reading"
    );
}
