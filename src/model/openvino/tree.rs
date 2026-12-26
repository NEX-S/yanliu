use super::{CACHE_ROWS, CONTEXT, ElementType, Index, Ranker, Result};

// One packed sequence per request, with room for an entire context plus a beam.
const WIDTH: usize = 96;
pub(super) const ROWS: usize = 32;
pub(super) const INPUTS: &[(&str, ElementType, &[i64])] = &[
    ("tokens", ElementType::I32, &[WIDTH as i64]),
    ("positions", ElementType::I32, &[WIDTH as i64]),
    ("mask", ElementType::F32, &[WIDTH as i64, WIDTH as i64]),
    ("rows", ElementType::I32, &[ROWS as i64]),
];

impl Ranker {
    fn set_context(&mut self, text: &str, reserve: usize) {
        let tokens = context_tokens(&self.index, text, reserve);
        if self.context != tokens {
            self.context = tokens;
            self.cache.clear();
            self.free.clear();
            self.free.extend((0..CACHE_ROWS).rev());
        }
    }

    fn fill(&mut self, texts: &[&str], current: &mut impl FnMut() -> bool) -> Result<bool> {
        debug_assert!(texts.len() <= CACHE_ROWS);
        let mut missing: Vec<_> = texts
            .iter()
            .copied()
            .filter(|t| !self.cache.contains_key(*t))
            .collect();
        missing.sort_unstable();
        missing.dedup();
        if missing.len() > self.free.len() {
            // All parent scores have been consumed before the beam advances.
            self.cache.retain(|key, row| {
                let keep = texts.contains(&key.as_str());
                if !keep {
                    self.free.push(*row);
                }
                keep
            });
        }
        let mut pending = missing.as_slice();
        while !pending.is_empty() {
            if !current() {
                return Ok(false);
            }
            let count = pack(
                &self.context,
                pending,
                &self.index,
                self.tokens.get_data_mut::<i32>()?,
                self.positions.get_data_mut::<i32>()?,
                self.mask.get_data_mut::<f32>()?,
                self.rows.get_data_mut::<i32>()?,
            );
            self.request.infer()?;
            if !current() {
                return Ok(false);
            }
            let data = self.output.get_data::<f32>()?;
            for (&prefix, scores) in pending[..count].iter().zip(data.chunks_exact(self.vocab)) {
                if !scores.iter().all(|x| x.is_finite()) {
                    return Err("nonfinite next-character distribution".into());
                }
                let row = self.free.pop().expect("batch fits the cache");
                let start = row * self.vocab;
                self.scores[start..start + self.vocab].copy_from_slice(scores);
                self.cache.insert(prefix.to_owned(), row);
            }
            pending = &pending[count..];
        }
        Ok(true)
    }

    fn log_probability(&self, row: usize, token: usize) -> f32 {
        self.scores[row * self.vocab + token]
    }

    pub(in crate::model) fn recall(
        &mut self,
        decoder: &crate::Decoder,
        raw: &str,
        context: &str,
        mut current: impl FnMut() -> bool,
    ) -> Result<Option<Vec<crate::Candidate>>> {
        let Some(plan) = decoder.neural_plan(raw, CONTEXT, |ch| self.contains_character(ch)) else {
            return Ok(Some(Vec::new()));
        };
        self.set_context(context, plan.longest);
        if !self.fill(&[""], &mut current)? {
            return Ok(None);
        }
        plan.search(
            self.cache[""],
            self,
            |ranker, &row, ch| ranker.log_probability(row, ranker.index[&ch] as usize),
            |ranker, branches, current| {
                let texts = branches.iter().map(|(_, t)| *t).collect::<Vec<_>>();
                if !ranker.fill(&texts, current)? {
                    return Ok(None);
                }
                Ok(Some(texts.iter().map(|t| ranker.cache[*t]).collect()))
            },
            &mut current,
        )
    }

    pub(in crate::model) fn log_probabilities(
        &mut self,
        context: &str,
        candidates: &[&str],
        mut current: impl FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>> {
        let reserve = candidates.iter().map(|x| x.chars().count()).max().unwrap();
        self.set_context(context, reserve);
        let mut needed = Vec::new();
        for (i, &text) in candidates.iter().enumerate() {
            for (offset, ch) in text.char_indices() {
                needed.push((&text[..offset], i, self.index[&ch] as usize));
            }
        }
        // Lexical order groups siblings and visits each prefix before its children.
        needed.sort_unstable();
        let mut totals = vec![0.; candidates.len()];
        for batch in needed.chunks(CACHE_ROWS) {
            let prefixes = batch
                .iter()
                .map(|(prefix, _, _)| *prefix)
                .collect::<Vec<_>>();
            if !self.fill(&prefixes, &mut current)? {
                return Ok(None);
            }
            for &(key, i, token) in batch {
                totals[i] += self.log_probability(self.cache[key], token);
            }
        }
        for (value, text) in totals.iter_mut().zip(candidates) {
            *value /= text.chars().count() as f32;
        }
        Ok(Some(totals))
    }
}

fn context_tokens(index: &Index, text: &str, reserve: usize) -> Vec<i32> {
    let skip = text.chars().count().saturating_sub(CONTEXT - 1 - reserve);
    std::iter::once(2)
        .chain(
            text.chars()
                .skip(skip)
                .map(|ch| index.get(&ch).copied().unwrap_or(1)),
        )
        .collect()
}

// Adjacent lexicographically sorted prefixes share their common branch. Only
// ancestors are visible: siblings never attend to one another.
fn pack(
    context: &[i32],
    texts: &[&str],
    index: &Index,
    tokens: &mut [i32],
    positions: &mut [i32],
    mask: &mut [f32],
    rows: &mut [i32],
) -> usize {
    tokens.fill(0);
    positions.fill(0);
    rows.fill(0);
    mask.fill(-10000.);
    for (i, &token) in context.iter().enumerate() {
        tokens[i] = token;
        positions[i] = i as i32;
        mask[i * WIDTH..=i * WIDTH + i].fill(0.);
    }
    let mut used = context.len();
    let mut path = [0; WIDTH];
    path[0] = used - 1;
    let mut previous = "";
    let mut count = 0;
    for (&text, row) in texts.iter().zip(rows) {
        let shared = text
            .chars()
            .zip(previous.chars())
            .take_while(|(a, b)| a == b)
            .count();
        let needed = text.chars().count() - shared;
        if used + needed > WIDTH {
            break;
        }
        let mut depth = shared + 1;
        for ch in text.chars().skip(shared) {
            let parent = path[depth - 1];
            positions[used] = positions[parent] + 1;
            tokens[used] = index[&ch];
            mask.copy_within(parent * WIDTH..(parent + 1) * WIDTH, used * WIDTH);
            mask[used * WIDTH + used] = 0.;
            path[depth] = used;
            depth += 1;
            used += 1;
        }
        *row = path[depth - 1] as i32;
        count += 1;
        previous = text;
    }
    for i in used..WIDTH {
        mask[i * WIDTH] = 0.;
    }
    assert!(count > 0);
    count
}

#[cfg(test)]
mod tests {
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
}
