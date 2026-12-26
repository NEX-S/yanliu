use super::*;

#[test]
fn context_reserves_the_longest_candidate_and_keeps_the_latest_characters() {
    let index = Index::from([('甲', 3), ('乙', 4)]);
    let text = "甲".repeat(100) + "乙丙";
    let tokens = context_tokens(&index, &text, 2);
    assert_eq!(tokens.len(), CONTEXT - 2);
    assert_eq!(tokens[0], 2);
    assert_eq!(&tokens[59..], &[3, 4, 1]);
    assert_eq!(context_tokens(&index, &text, CONTEXT - 1), [2]);
}

#[test]
fn packed_paths_share_ancestors_but_cannot_see_siblings() {
    let index = Index::from([('天', 3), ('气', 4), ('空', 5), ('下', 6)]);
    let mut tokens = [0; WIDTH];
    let mut positions = [0; WIDTH];
    let mut mask = [0.; WIDTH * WIDTH];
    let mut rows = [0; ROWS];
    let count = pack(
        &[2, 7],
        &["", "天", "天下", "天气", "天空"],
        &index,
        &mut tokens,
        &mut positions,
        &mut mask,
        &mut rows,
    );
    assert_eq!(count, 5);
    for (i, expected) in [
        vec![2, 7],
        vec![2, 7, 3],
        vec![2, 7, 3, 6],
        vec![2, 7, 3, 4],
        vec![2, 7, 3, 5],
    ]
    .iter()
    .enumerate()
    {
        let end = rows[i] as usize;
        let visible: Vec<_> = (0..WIDTH)
            .filter(|&j| mask[end * WIDTH + j] == 0.)
            .collect();
        assert_eq!(
            visible.iter().map(|&j| tokens[j]).collect::<Vec<_>>(),
            *expected
        );
        assert_eq!(positions[end] as usize, expected.len() - 1);
    }
    let long = "天".repeat(62);
    let other = "下".repeat(62);
    let count = pack(
        &[2],
        &[&other, &long],
        &index,
        &mut tokens,
        &mut positions,
        &mut mask,
        &mut rows,
    );
    assert_eq!(count, 1);
    assert_eq!(positions[rows[0] as usize], 62);
}
