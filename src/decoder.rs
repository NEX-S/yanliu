mod neural;

use crate::dictionary::{Dictionary, Entry, Rows};
use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum CandidateSource {
    ExactDictionary,
    Composed,
    Completion,
    User,
    /// One lowercase byte inserted before a typed raw byte; ends is the recalled reading.
    MissingLetter {
        at: usize,
        to: u8,
        ends: Vec<u16>,
    },
    /// One raw ASCII byte replaced by a same-row QWERTY neighbor.
    NeighborSubstitution {
        at: usize,
        to: u8,
        ends: Vec<u16>,
    },
    /// Adjacent raw ASCII bytes swapped; ends records the recalled reading.
    Transposition {
        at: usize,
        ends: Vec<u16>,
    },
}
impl CandidateSource {
    pub(crate) fn is_correction(&self) -> bool {
        matches!(
            self,
            Self::Transposition { .. }
                | Self::NeighborSubstitution { .. }
                | Self::MissingLetter { .. }
        )
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub text: String,
    pub consumed: usize,
    pub source: CandidateSource,
    pub score: f32,
}

impl Candidate {
    /// A completion can consume every input byte but still contain untyped text.
    pub fn converts(&self, input: &str) -> bool {
        self.consumed == input.len() && self.source != CandidateSource::Completion
    }

    pub(crate) fn competes_with(&self, leader: &Self, input: &str) -> bool {
        self.converts(input) && self.source.is_correction() == leader.source.is_correction()
    }

    /// Full conversion backed by an ordinary or learned path, never a completion or correction.
    pub(crate) fn is_complete_conversion(&self, input: &str) -> bool {
        self.converts(input) && !self.source.is_correction()
    }

    /// Menu group before learning counts: complete ordinary conversion, complete
    /// completion/correction, partial after a closed syllable, other partial.
    pub(crate) fn rank_class(&self, input: &str) -> u8 {
        if self.is_complete_conversion(input) {
            3
        } else if self.consumed == input.len() {
            2
        } else if self.consumed > 0 && input.as_bytes()[self.consumed - 1] == b'\'' {
            1
        } else {
            0
        }
    }
}

pub(crate) fn is_input_byte(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'\''
}

pub(crate) fn single_initial(input: &str) -> bool {
    input.len() == 1 && b"bpmfdtnlgkhjqxrzcsyw".contains(&input.as_bytes()[0].to_ascii_lowercase())
}

const INITIAL_DIGRAPHS: [&str; 3] = ["zh", "ch", "sh"];

pub const MAX_INPUT_BYTES: usize = 128;
const BEAM: usize = 12;
const FULL_LIMIT: usize = 24;
const CANDIDATE_LIMIT: usize = 32;
/// Dictionary entries offered per (start, end) span.
const SPAN_ENTRIES: usize = 64;
/// Verbatim readings reserved beside the composed beam.
const RESERVED_READINGS: usize = 8;
/// Representatives kept per distinct syllabification among reserved readings.
const READING_REPRESENTATIVES: usize = 2;
/// Extra slots shared by all typo corrections, which only short raw input gets.
const CORRECTION_LIMIT: usize = 8;
const MAX_CORRECTION_BYTES: usize = 24;

#[derive(Debug)]
pub struct Decoder {
    dictionary: Dictionary,
}
#[derive(Default)]
struct State {
    text: String,
    score: f32,
    composed: bool,
    completion: bool,
}
/// Session-owned prefix beams. Completion states never become parents.
#[derive(Default)]
pub(crate) struct DecodeCache {
    input: String,
    beams: Vec<Vec<State>>,
}
impl Decoder {
    pub fn new(dictionary: Dictionary) -> Self {
        Self { dictionary }
    }
    pub fn decode(&self, input: &str) -> Vec<Candidate> {
        self.decode_cached(input, &mut DecodeCache::default())
            .unwrap_or_default()
    }
    pub(crate) fn decode_cached(
        &self,
        input: &str,
        cache: &mut DecodeCache,
    ) -> Option<Vec<Candidate>> {
        let Some(input) = scan_input(input) else {
            *cache = DecodeCache::default();
            return None;
        };
        let mut candidates = self.decode_ordinary_cached(&input, cache);
        // Corrections start after the first letter and exclude initial digraphs.
        if input.raw.len() <= MAX_CORRECTION_BYTES
            && input.key.len() > 1
            && !INITIAL_DIGRAPHS.contains(&input.key.as_str())
        {
            let limit = candidates.len() + CORRECTION_LIMIT;
            self.append_swaps_and_neighbors(&input, &mut candidates, limit);
            self.append_missing_letters(&input, &mut candidates, limit);
        }
        self.append_syllable_characters(&input, &mut candidates);
        Some(candidates)
    }

    fn decode_ordinary_cached(
        &self,
        input: &ScannedInput<'_>,
        cache: &mut DecodeCache,
    ) -> Vec<Candidate> {
        // A separator affects only spans extending past it. The last beam must
        // always be replayed to interleave completions with exact matches.
        let shared = input
            .raw
            .bytes()
            .zip(cache.input.bytes())
            .take_while(|(a, b)| a == b)
            .filter(|(a, _)| *a != b'\'')
            .count();
        let first_end = (shared + 1).min(input.key.len());
        cache.beams.truncate(first_end);
        if cache.beams.is_empty() {
            cache.beams.push(vec![State::default()]);
        }
        cache.beams.resize_with(input.key.len() + 1, Vec::new);
        let mut mixed = self.fill_beams(&input.key, &input.boundaries, first_end, &mut cache.beams);
        // Four initials are four separate syllables even when the greedy parser
        // reads "ch" as one initial or "a" as a whole syllable. A normal pinyin
        // prefix keeps its usual menu; its four-initial matches remain browsable.
        if input.key.len() == 4 && !self.dictionary.exact_prefix(&input.key).1 {
            for entry in self.four_initials(&input.key).take(BEAM) {
                offer(&mut mixed, &cache.beams[0], &entry, false);
            }
        }
        if single_initial(input.raw) {
            // A bare initial confirms one character, but never becomes a parent of longer input.
            for entry in self
                .dictionary
                .by_initials(input.key.as_bytes())
                .filter(|entry| is_single_han(entry))
                .take(SPAN_ENTRIES)
            {
                offer(&mut mixed, &cache.beams[0], &entry, false);
            }
        }
        cache.input.clear();
        cache.input.push_str(input.raw);
        let reserved = reserve_readings(self.dictionary.exact(&input.key), input);
        assemble_picks(&mixed, &cache.beams, &reserved, input)
    }

    /// Extends beams for spans the cache does not cover yet, and returns the
    /// final-span beam, the only one that mixes in completions.
    fn fill_beams(
        &self,
        key: &str,
        boundaries: &[usize],
        first_end: usize,
        beams: &mut [Vec<State>],
    ) -> Vec<State> {
        let n = key.len();
        let mut mixed = Vec::new();
        // Preserve each target's original start/entry/parent update order. Only
        // the current final target interleaves exact and completion entries.
        for end in first_end..=n {
            let (parents, targets) = beams.split_at_mut(end);
            let exact = &mut targets[0];
            let mut abbreviate = false;
            for (start, previous) in parents.iter().enumerate() {
                if previous.is_empty() {
                    continue;
                }
                let matched = if start == 0 {
                    let (matched, is_prefix) = self.dictionary.exact_prefix(&key[..end]);
                    abbreviate = !is_prefix;
                    matched
                } else {
                    self.dictionary.exact(&key[start..end])
                };
                for entry in matched
                    .filter(|entry| allowed(entry, start, end, boundaries))
                    .take(SPAN_ENTRIES)
                {
                    if end == n {
                        offer(&mut mixed, previous, &entry, false);
                    }
                    offer(exact, previous, &entry, false);
                }
                if end == n {
                    for entry in self
                        .dictionary
                        .completions(&key[start..])
                        .filter(|entry| allowed(entry, start, n, boundaries))
                        .take(SPAN_ENTRIES)
                    {
                        offer(&mut mixed, previous, &entry, true);
                    }
                }
            }
            // An explicit split distinguishes xi'anq from xianq. Offer this
            // shorthand only at the current end so ni'h cannot parent ni'ha.
            if (abbreviate || (end == n && boundaries.iter().any(|&boundary| boundary < end)))
                && let Some(pieces) = abbreviation(&self.dictionary, &key[..end], boundaries)
            {
                let initials: Vec<u8> = pieces
                    .iter()
                    .map(|(typed, _)| typed.as_bytes()[0])
                    .collect();
                for entry in self
                    .dictionary
                    .by_initials(&initials)
                    .filter(|entry| abbreviation_matches(entry, &pieces))
                {
                    if end == n {
                        offer(&mut mixed, &parents[0], &entry, false);
                    }
                    if abbreviate {
                        offer(exact, &parents[0], &entry, false);
                    }
                }
            }
        }
        mixed
    }

    /// One adjacent swap, then one same-row neighbor substitution: at most 276 and
    /// 600 exact lookups for 24 letters, 64 rows each. Earlier tuples, including
    /// completions, win.
    fn append_swaps_and_neighbors(
        &self,
        input: &ScannedInput<'_>,
        candidates: &mut Vec<Candidate>,
        limit: usize,
    ) {
        let ScannedInput {
            key,
            raw_ends,
            boundaries,
            ..
        } = input;
        let key = key.as_bytes();
        // Appends unseen exact readings of an edited prefix; true once the budget is spent.
        let mut push = |edited: &[u8], source: &dyn Fn(Vec<u16>) -> CandidateSource| {
            let consumed = raw_ends[edited.len()];
            let edited = std::str::from_utf8(edited).expect("edits keep ASCII");
            for entry in self.dictionary.exact(edited).take(SPAN_ENTRIES) {
                if allowed(&entry, 0, edited.len(), boundaries)
                    && !candidates
                        .iter()
                        .any(|c| c.text == entry.text && c.consumed == consumed)
                {
                    candidates.push(Candidate {
                        text: entry.text.to_string(),
                        consumed,
                        source: source(entry.ends.to_vec()),
                        score: extended_score(0.0, entry.prior(), false),
                    });
                    if candidates.len() == limit {
                        return true;
                    }
                }
            }
            false
        };
        let mut edited = key.to_vec();
        for end in (2..=key.len()).rev() {
            for left in 0..end - 1 {
                let at = raw_ends[left];
                if raw_ends[left + 1] != at + 1 || key[left] == key[left + 1] {
                    continue;
                }
                edited.swap(left, left + 1);
                if push(&edited[..end], &|ends| CandidateSource::Transposition {
                    at,
                    ends,
                }) {
                    return;
                }
                edited.swap(left, left + 1);
            }
        }
        // Spaces separate and pad the keyboard rows.
        const QWERTY: &[u8] = b" qwertyuiop asdfghjkl zxcvbnm ";
        for end in (1..=key.len()).rev() {
            for left in 0..end {
                let at = raw_ends[left];
                let index = QWERTY
                    .iter()
                    .position(|&byte| byte == key[left])
                    .expect("scanner validated lowercase");
                for to in [QWERTY[index - 1], QWERTY[index + 1]] {
                    if to == b' ' {
                        continue;
                    }
                    edited[left] = to;
                    if push(&edited[..end], &|ends| {
                        CandidateSource::NeighborSubstitution { at, to, ends }
                    }) {
                        return;
                    }
                    edited[left] = key[left];
                }
            }
        }
    }

    fn append_missing_letters(
        &self,
        input: &ScannedInput<'_>,
        candidates: &mut Vec<Candidate>,
        limit: usize,
    ) {
        if candidates.len() >= limit {
            return;
        }
        let ScannedInput {
            key,
            raw_ends,
            boundaries,
            ..
        } = input;
        // A callback order is not candidate priority. Keep only the best remaining
        // K tuples by raw consumption, static score, then insertion order ties.
        // Visit every branch, including later full prefixes.
        type Priority = (Reverse<usize>, usize, u8, usize, usize);
        let remaining = limit - candidates.len();
        let mut picks: Vec<(Priority, Candidate)> = Vec::with_capacity(remaining);
        self.dictionary
            .visit_missing_letter_prefixes(key, |end, p, to, rows| {
                let consumed = raw_ends[end];
                let first_slot = if p == 0 { 0 } else { raw_ends[p - 1] + 1 };
                for at in first_slot..=raw_ends[p] {
                    for (row, entry) in rows.clone().take(SPAN_ENTRIES).enumerate() {
                        // Insertion before a separator shifts that boundary by one letter.
                        if !boundaries.iter().all(|&boundary| {
                            boundary > end
                                || entry.ends.contains(
                                    &((boundary + usize::from(at < raw_ends[boundary])) as u16),
                                )
                        }) || candidates
                            .iter()
                            .any(|c| c.text == entry.text && c.consumed == consumed)
                        {
                            continue;
                        }
                        let priority = (Reverse(consumed), p, to, at, row);
                        let completion = at == consumed;
                        let score = extended_score(0.0, entry.prior(), completion);
                        let compare = |(old_priority, old): &(Priority, Candidate)| {
                            old_priority
                                .0
                                .cmp(&priority.0)
                                .then_with(|| score.total_cmp(&old.score))
                                .then_with(|| old_priority.cmp(&priority))
                        };
                        if let Some(i) = picks
                            .iter()
                            .position(|(_, c)| c.text == entry.text && c.consumed == consumed)
                        {
                            if compare(&picks[i]).is_le() {
                                continue;
                            }
                            picks.remove(i);
                        }
                        if picks.len() == remaining && compare(picks.last().unwrap()).is_le() {
                            continue;
                        }
                        let candidate = Candidate {
                            text: entry.text.to_string(),
                            consumed,
                            source: if completion {
                                CandidateSource::Completion
                            } else {
                                CandidateSource::MissingLetter {
                                    at,
                                    to,
                                    ends: entry.ends.to_vec(),
                                }
                            },
                            score,
                        };
                        if picks.len() == remaining {
                            picks.pop();
                        }
                        let i = picks.partition_point(|old| compare(old).is_lt());
                        picks.insert(i, (priority, candidate));
                    }
                }
            });
        candidates.extend(picks.into_iter().map(|(_, candidate)| candidate));
    }

    /// A single syllable, including an explicitly closed first segment, keeps all
    /// its characters browsable beyond the search beam.
    fn append_syllable_characters(
        &self,
        input: &ScannedInput<'_>,
        candidates: &mut Vec<Candidate>,
    ) {
        let end = input.boundaries.first().copied().unwrap_or(input.key.len());
        let consumed = input.raw_ends[end];
        for entry in self.dictionary.exact(&input.key[..end]) {
            if entry.ends.len() != 1
                || entry.text.chars().count() != 1
                || candidates.iter().any(|old| {
                    old.text == entry.text
                        && old.consumed == consumed
                        && old.source != CandidateSource::Completion
                })
            {
                continue;
            }
            candidates.push(Candidate {
                text: entry.text.to_string(),
                consumed,
                source: CandidateSource::ExactDictionary,
                score: extended_score(0.0, entry.prior(), false),
            });
        }
    }

    fn four_initials<'a>(&'a self, key: &'a str) -> impl Iterator<Item = Entry<'a>> {
        self.dictionary
            .by_initials(key.as_bytes())
            .filter(|entry| entry.text.chars().count() == 4)
    }

    /// Browsing appends direct dictionary matches without reordering the displayed menu.
    pub(crate) fn browse(&self, raw: &str, candidates: &mut Vec<Candidate>) {
        let Some(input) = scan_input(raw) else { return };
        let mut append_word = |entry: Entry<'_>| {
            if !candidates
                .iter()
                .any(|c| c.text == entry.text && c.converts(raw) && !c.source.is_correction())
            {
                candidates.push(Candidate {
                    text: entry.text.to_owned(),
                    consumed: raw.len(),
                    source: CandidateSource::ExactDictionary,
                    score: extended_score(0.0, entry.prior(), false),
                });
            }
        };
        for entry in self.dictionary.exact(&input.key).filter(|entry| {
            entry.ends.len() == 4
                && entry.text.chars().count() == 4
                && allowed(entry, 0, input.key.len(), &input.boundaries)
        }) {
            append_word(entry);
        }
        if input.key.len() == 4 {
            for entry in self.four_initials(&input.key) {
                append_word(entry);
            }
        }
        let end = input.boundaries.first().copied().unwrap_or(input.key.len());
        let characters = self.dictionary.browsable(&input.key[..end]);
        if characters.is_empty() {
            return;
        }
        let consumed = input.raw_ends[end];
        let mut seen: HashSet<char> = candidates
            .iter()
            .filter(|c| c.consumed == consumed && c.source != CandidateSource::Completion)
            .filter_map(|c| {
                let mut chars = c.text.chars();
                let ch = chars.next()?;
                chars.next().is_none().then_some(ch)
            })
            .collect();
        candidates.extend(
            characters
                .iter()
                .filter(|&&ch| seen.insert(ch))
                .map(|ch| Candidate {
                    text: ch.to_string(),
                    consumed,
                    source: CandidateSource::ExactDictionary,
                    score: -2.0, // Zero lexical weight: the extended table supplies readings, not frequencies.
                }),
        );
    }
}
/// One validated view shared by ordinary recall, corrections and character browsing.
struct ScannedInput<'a> {
    raw: &'a str,
    /// Lowercase letters without apostrophes.
    key: String,
    /// Raw offset after the first i letters and any apostrophes that follow them,
    /// which is also the raw position of letter i.
    raw_ends: Vec<usize>,
    /// Key offsets of apostrophes.
    boundaries: Vec<usize>,
}
fn scan_input(input: &str) -> Option<ScannedInput<'_>> {
    let valid = !input.is_empty()
        && input.len() <= MAX_INPUT_BYTES
        && input.bytes().all(is_input_byte)
        && !input.starts_with('\'')
        && !input.contains("''");
    if !valid {
        return None;
    }
    let mut key = String::with_capacity(input.len());
    let mut raw_ends = Vec::with_capacity(input.len() + 1);
    raw_ends.push(0);
    let mut boundaries = Vec::new();
    for (i, b) in input.bytes().enumerate() {
        if b == b'\'' {
            boundaries.push(key.len());
            *raw_ends.last_mut().unwrap() = i + 1;
        } else {
            key.push(char::from(b.to_ascii_lowercase()));
            raw_ends.push(i + 1);
        }
    }
    Some(ScannedInput {
        raw: input,
        key,
        raw_ends,
        boundaries,
    })
}
/// Reserve direct lexical readings alongside composition: a different
/// syllabification must not disappear solely because its beam score is lower.
fn reserve_readings<'a>(exact_full: Rows<'a>, input: &ScannedInput<'_>) -> Vec<Entry<'a>> {
    let eligible = exact_full.filter(|entry| allowed(entry, 0, input.key.len(), &input.boundaries));
    // Two representatives retain alternatives sharing one syllabification.
    let mut readings = HashMap::new();
    let diverse = eligible
        .clone()
        .filter(|entry| {
            let count = readings.entry(entry.ends).or_insert(0usize);
            *count += 1;
            *count <= READING_REPRESENTATIVES
        })
        .take(RESERVED_READINGS);
    eligible.take(RESERVED_READINGS).chain(diverse).collect()
}
impl State {
    fn candidate(&self, consumed: usize) -> Candidate {
        Candidate {
            text: self.text.clone(),
            consumed,
            source: if self.completion {
                CandidateSource::Completion
            } else if self.composed {
                CandidateSource::Composed
            } else {
                CandidateSource::ExactDictionary
            },
            score: self.score,
        }
    }
}

fn assemble_picks(
    mixed: &[State],
    beams: &[Vec<State>],
    reserved: &[Entry<'_>],
    input: &ScannedInput<'_>,
) -> Vec<Candidate> {
    let mut menu = Vec::with_capacity(CANDIDATE_LIMIT);
    let consumed = input.raw.len();
    menu.extend(mixed.iter().map(|state| state.candidate(consumed)));
    for entry in reserved {
        let score = extended_score(0.0, entry.prior(), false);
        if let Some(existing) = menu.iter_mut().find(|c| c.text == entry.text) {
            if score > existing.score {
                existing.score = score;
                existing.source = CandidateSource::ExactDictionary;
            }
        } else {
            menu.push(Candidate {
                text: entry.text.to_owned(),
                consumed,
                source: CandidateSource::ExactDictionary,
                score,
            });
        }
    }
    menu.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.text.cmp(&b.text))
    });
    if menu.len() > FULL_LIMIT {
        let reserved: HashSet<_> = reserved.iter().map(|entry| entry.text).collect();
        let mut slots = 0..FULL_LIMIT - reserved.len();
        menu.retain(|c| reserved.contains(c.text.as_str()) || slots.next().is_some());
    }

    // Each prefix beam is already sorted and unique, and distinct ends consume
    // distinct raw byte counts. Visit explicit boundaries first, longest first.
    let n = input.key.len();
    let closed = input
        .boundaries
        .iter()
        .rev()
        .copied()
        .filter(|&end| end < n);
    let open = (1..n)
        .rev()
        .filter(|&end| input.raw.as_bytes()[input.raw_ends[end] - 1] != b'\'');
    let partial = closed.chain(open).flat_map(|end| {
        beams[end]
            .iter()
            .map(move |state| state.candidate(input.raw_ends[end]))
    });
    menu.extend(partial.take(CANDIDATE_LIMIT - menu.len()));
    menu
}

// Unicode 17 CJK unified/compatibility ideographs and ideographic zero.
fn is_single_han(entry: &Entry<'_>) -> bool {
    if entry.ends.len() != 1 {
        return false;
    }
    let mut chars = entry.text.chars();
    matches!(
        chars.next(),
        Some(
            '〇'
            | '\u{3400}'..='\u{4dbf}'
            | '\u{4e00}'..='\u{9fff}'
            | '\u{f900}'..='\u{fa6d}'
            | '\u{fa70}'..='\u{fad9}'
            | '\u{20000}'..='\u{2a6df}'
            | '\u{2a700}'..='\u{2b81d}'
            | '\u{2b820}'..='\u{2cead}'
            | '\u{2ceb0}'..='\u{2ebe0}'
            | '\u{2ebf0}'..='\u{2ee5d}'
            | '\u{2f800}'..='\u{2fa1d}'
            | '\u{30000}'..='\u{3134a}'
            | '\u{31350}'..='\u{33479}',
        )
    ) && chars.next().is_none()
}

fn allowed(entry: &Entry<'_>, start: usize, end: usize, boundaries: &[usize]) -> bool {
    boundaries
        .iter()
        .all(|&b| b <= start || b > end || entry.ends.contains(&((b - start) as u16)))
}
/// Splits a span into complete syllables and bare initials (zh, ch, sh or one
/// letter). Explicit boundaries must fall between pieces, and at least one piece
/// must be an initial.
fn abbreviation<'a>(
    dictionary: &Dictionary,
    key: &'a str,
    boundaries: &[usize],
) -> Option<Vec<(&'a str, bool)>> {
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < key.len() {
        let end = boundaries
            .iter()
            .copied()
            .find(|&boundary| boundary > start)
            .unwrap_or(key.len())
            .min(key.len());
        let rest = &key[start..end];
        let (len, complete) = match dictionary.longest_syllable(rest) {
            Some(len) => (len, true),
            None if INITIAL_DIGRAPHS
                .iter()
                .any(|initial| rest.starts_with(initial)) =>
            {
                (2, false)
            }
            None => (1, false),
        };
        pieces.push((&rest[..len], complete));
        start += len;
    }
    pieces
        .iter()
        .any(|&(_, complete)| !complete)
        .then_some(pieces)
}
fn abbreviation_matches(entry: &Entry<'_>, pieces: &[(&str, bool)]) -> bool {
    entry.ends.len() == pieces.len()
        && entry
            .syllables()
            .zip(pieces)
            .all(|(syllable, &(typed, complete))| {
                if complete {
                    syllable == typed
                } else {
                    syllable.starts_with(typed)
                }
            })
}
fn extended_score(parent_score: f32, prior: f32, completion: bool) -> f32 {
    parent_score + prior - 2.0 - if completion { 0.8 } else { 0.0 }
}
fn ranks_before(a: &State, b: &State) -> bool {
    b.score
        .total_cmp(&a.score)
        .then(a.text.cmp(&b.text))
        .is_lt()
}
fn offer(states: &mut Vec<State>, parents: &[State], entry: &Entry<'_>, completion: bool) {
    let prior = entry.prior();
    for parent in parents {
        let score = extended_score(parent.score, prior, completion);
        // Parents are sorted by score. A lower extension can only displace
        // a completion of the same text, even when that parent comes later.
        if states.len() == BEAM && score.total_cmp(&states[BEAM - 1].score).is_lt() {
            if completion || !states.iter().any(|s| s.completion) {
                break;
            }
            if !states
                .iter()
                .any(|s| s.completion && s.text.strip_prefix(&parent.text) == Some(entry.text))
            {
                continue;
            }
        }
        let mut text = String::with_capacity(parent.text.len() + entry.text.len());
        text.push_str(&parent.text);
        text.push_str(entry.text);
        push_state(
            states,
            State {
                text,
                score,
                composed: !parent.text.is_empty(),
                completion,
            },
        );
    }
}
fn push_state(states: &mut Vec<State>, state: State) {
    if let Some(index) = states
        .iter()
        .position(|existing| existing.text == state.text)
    {
        let existing = &states[index];
        let replace = (existing.completion && !state.completion)
            || (existing.completion == state.completion && state.score > existing.score);
        if !replace {
            return;
        }
        states.remove(index);
    } else if states.len() == BEAM {
        if !ranks_before(&state, &states[BEAM - 1]) {
            return;
        }
        states.pop();
    }
    let index = states.partition_point(|existing| ranks_before(existing, &state));
    states.insert(index, state);
}

#[cfg(test)]
mod tests;
