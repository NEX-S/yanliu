use super::*;
use crate::Dictionary;
use std::io::Cursor;
#[test]
fn boundary_cursor_edits_keep_fresh_tuple_bits() {
    let d = Arc::new(Decoder::new(
        Dictionary::from_rime_reader(Cursor::new("...\n前\tni\t10\n后\thao\t10\n")).unwrap(),
    ));
    let mut s = Session::new(d.clone(), None);
    let check = |s: &Session| {
        let mut fresh = Session::new(d.clone(), None);
        fresh.insert(s.input()).unwrap();
        let tuples = |cs: &[Candidate]| {
            cs.iter()
                .map(|c| {
                    (
                        c.text.clone(),
                        c.consumed,
                        c.source.clone(),
                        c.score.to_bits(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            tuples(s.candidates()),
            tuples(fresh.candidates()),
            "{}",
            s.input()
        );
    };
    for ch in ["n", "i", "'", "h", "a", "o"] {
        s.insert(ch).unwrap();
        check(&s);
    }
    s.backspace();
    check(&s);
    s.insert("o").unwrap();
    check(&s);
    s.move_cursor(-3);
    s.backspace();
    check(&s); // Delete the interior apostrophe.
    s.insert("'").unwrap();
    check(&s);
    s.move_cursor(-1);
    s.delete_forward();
    check(&s);
    s.insert("'").unwrap();
    check(&s);
    s.move_cursor(128);
    s.insert("'").unwrap();
    check(&s);
    s.backspace();
    check(&s);
}
#[test]
fn boundary_partial_survives_static_learning_and_valid_model_proposals() {
    let mut rows = String::from("...\n前\tni\t10\n后\thao\t10\n候\tni hao\t9\n");
    for i in 0..40 {
        rows.push_str(&format!("长{i:02}\tni ha\t{}\n", 1000 - i));
    }
    let d = Arc::new(Decoder::new(
        Dictionary::from_rime_reader(Cursor::new(rows)).unwrap(),
    ));
    let learning = Arc::new(Learning::new(false));
    let mut s = Session::new(d.clone(), Some(learning.clone()));
    s.insert("ni'hao").unwrap();
    let partial = s
        .candidates()
        .iter()
        .position(|c| c.text == "前" && c.consumed == 3)
        .unwrap();
    let first_partial = s.candidates().iter().position(|c| c.consumed < 6).unwrap();
    assert_eq!(partial, first_partial);
    let before = s.candidates().to_vec();
    let index = s
        .candidates()
        .iter()
        .rposition(|c| c.consumed == 6 && c.source != CandidateSource::Completion)
        .unwrap();
    assert!(index > 0);
    assert!(
        s.apply_candidates(
            s.revision(),
            s.candidates().to_vec(),
            &crate::model::Promotion::for_test(Some(index), &[])
        )
        .is_some()
    );
    assert!(s.candidates().iter().any(|c| c == &before[partial]));
    let index = s
        .candidates()
        .iter()
        .position(|c| c.text == "前" && c.consumed == 3)
        .unwrap();
    assert_eq!(s.select(index).as_deref(), Some("前"));
    assert_eq!(s.input(), "hao");
    let mut fresh = Session::new(d, Some(learning));
    fresh.insert("ni'hao").unwrap();
    let partial = fresh
        .candidates()
        .iter()
        .position(|c| c.text == "前" && c.consumed == 3)
        .unwrap();
    assert_eq!(fresh.candidates()[partial].source, CandidateSource::User);
    assert!(
        fresh.candidates()[..partial]
            .iter()
            .all(|c| c.consumed == 6)
    );
}
