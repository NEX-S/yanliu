use std::{
    cmp::Ordering,
    collections::HashMap,
    fmt,
    fs::File,
    io::{self, BufRead, BufReader, Read},
    ops::Range,
    path::{Path, PathBuf},
    thread,
};

#[derive(Debug)]
pub enum DictionaryError {
    Io(io::Error),
    InvalidRow {
        line: usize,
        detail: String,
    },
    AtPath {
        path: PathBuf,
        cause: Box<DictionaryError>,
    },
    Empty,
}
impl fmt::Display for DictionaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(cause) => cause.fmt(f),
            Self::InvalidRow { line, detail } => write!(f, "dictionary line {line}: {detail}"),
            Self::AtPath { path, cause } => write!(f, "{}: {cause}", path.display()),
            Self::Empty => write!(f, "dictionary has no usable entries"),
        }
    }
}
impl std::error::Error for DictionaryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(cause) => Some(cause),
            Self::AtPath { cause, .. } => Some(cause.as_ref()),
            _ => None,
        }
    }
}
impl From<io::Error> for DictionaryError {
    fn from(cause: io::Error) -> Self {
        Self::Io(cause)
    }
}

const USER_MAX_BYTES: u64 = 8 * 1024 * 1024;
const USER_MAX_ENTRIES: usize = 10_000;
const USER_MAX_KEY_BYTES: usize = 128;

#[derive(Debug)]
pub(crate) struct Entry<'a> {
    pub text: &'a str,
    pub key: &'a str,
    pub ends: &'a [u16],
    pub weight: f32,
}
impl Entry<'_> {
    pub(crate) fn syllables(&self) -> impl Iterator<Item = &str> {
        let mut start = 0;
        self.ends.iter().map(move |&end| {
            let syllable = &self.key[start..usize::from(end)];
            start = usize::from(end);
            syllable
        })
    }
    fn initials(&self) -> impl Iterator<Item = u8> {
        self.syllables().map(|syllable| syllable.as_bytes()[0])
    }
    pub(crate) fn prior(&self) -> f32 {
        (self.weight + 1.0).ln() / 14.0
    }
}
#[derive(Debug)]
struct Record {
    text_start: u32,
    key_start: u32,
    key_len: u16,
    ends_len: u16,
    ends_start: u32,
    weight: f32,
}
impl Record {
    fn text<'a>(&self, strings: &'a str) -> &'a str {
        &strings[self.text_start as usize..self.key_start as usize]
    }
    fn ends<'a>(&self, ends: &'a [u16]) -> &'a [u16] {
        let start = self.ends_start as usize;
        &ends[start..start + usize::from(self.ends_len)]
    }
    fn cmp_priority(&self, other: &Self, strings: &str) -> Ordering {
        other
            .weight
            .total_cmp(&self.weight)
            .then_with(|| self.text(strings).cmp(other.text(strings)))
    }
    fn key<'a>(&self, strings: &'a str) -> &'a str {
        let start = self.key_start as usize;
        &strings[start..start + usize::from(self.key_len)]
    }
    fn entry<'a>(&self, strings: &'a str, ends: &'a [u16]) -> Entry<'a> {
        Entry {
            text: self.text(strings),
            key: self.key(strings),
            ends: self.ends(ends),
            weight: self.weight,
        }
    }
}
#[derive(Clone)]
pub(crate) struct Rows<'a> {
    dictionary: &'a Dictionary,
    records: std::slice::Iter<'a, Record>,
}
impl Rows<'_> {
    fn is_empty(&self) -> bool {
        self.records.as_slice().is_empty()
    }
}
impl<'a> Iterator for Rows<'a> {
    type Item = Entry<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        self.records
            .next()
            .map(|record| record.entry(&self.dictionary.strings, &self.dictionary.ends))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.records.size_hint()
    }
}

// Zero padding puts a short key before every extension of it.
const PREFIX_STRIDES: [usize; 3] = [27 * 27, 27, 1];

fn bucket(bytes: impl Iterator<Item = u8>) -> usize {
    bytes
        .zip(PREFIX_STRIDES)
        .map(|(byte, stride)| usize::from(byte - b'a' + 1) * stride)
        .sum()
}

fn equal_range<T>(rows: &[T], cmp: impl Fn(&T) -> Ordering) -> Range<usize> {
    let start = rows.partition_point(|row| cmp(row).is_lt());
    // Most spelling edits miss. Keep the insertion point for prefix queries.
    if rows.get(start).is_none_or(|row| !cmp(row).is_eq()) {
        return start..start;
    }
    start..rows.partition_point(|row| cmp(row).is_le())
}

/// Sorted concatenated-pinyin index, partitioned by the first three letters.
#[derive(Debug)]
pub struct Dictionary {
    browse: HashMap<String, Vec<char>>,
    entries: Vec<Record>,
    bucket_starts: Vec<u32>,
    strings: String,
    ends: Vec<u16>,
    /// Prefixes ending inside a final syllable, so querying "n" never visits words beginning with "na".
    completions: Vec<Vec<u32>>,
    /// Entry indices ordered by syllable initials, then weight.
    abbrev: Vec<u32>,
    /// Trie of every syllable spelling.
    syllables: Vec<SyllableNode>,
}
#[derive(Debug, Default)]
struct SyllableNode {
    next: [u32; 26],
    done: bool,
}
impl Dictionary {
    fn empty() -> Self {
        Self {
            browse: HashMap::new(),
            entries: Vec::new(),
            bucket_starts: Vec::new(),
            strings: String::new(),
            ends: Vec::new(),
            completions: Vec::new(),
            abbrev: Vec::new(),
            syllables: Vec::new(),
        }
    }
    /// Merge an explicitly selected user table before building the shared indexes.
    pub fn load_dir(
        path: impl AsRef<Path>,
        user_dictionary: Option<&Path>,
    ) -> Result<Self, DictionaryError> {
        let mut dictionary = Self::empty();
        for name in ["8105.dict.yaml", "base.dict.yaml", "ext.dict.yaml"] {
            read_file(&path.as_ref().join(name), Table::Main, &mut dictionary)?;
        }
        read_file(
            &path.as_ref().join("41448.dict.yaml"),
            Table::Browse,
            &mut dictionary,
        )?;
        if let Some(path) = user_dictionary {
            read_file(path, Table::User, &mut dictionary)?;
        }
        dictionary.build_indexes()
    }
    pub fn from_rime_reader(reader: impl BufRead) -> Result<Self, DictionaryError> {
        let mut dictionary = Self::empty();
        read(reader, Table::Main, &mut dictionary)?;
        dictionary.build_indexes()
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    fn build_indexes(mut self) -> Result<Self, DictionaryError> {
        if self.entries.is_empty() {
            return Err(DictionaryError::Empty);
        }
        let strings = self.strings.as_str();
        let ends = self.ends.as_slice();
        self.entries.sort_unstable_by(|a, b| {
            a.key(strings)
                .cmp(b.key(strings))
                .then_with(|| a.text(strings).cmp(b.text(strings)))
                .then_with(|| a.ends(ends).cmp(b.ends(ends)))
                .then_with(|| b.weight.total_cmp(&a.weight))
        });
        self.entries.dedup_by(|a, b| {
            a.key(strings) == b.key(strings)
                && a.text(strings) == b.text(strings)
                && a.ends(ends) == b.ends(ends)
        });
        // Corrections expose the first reading. Prefer the longer leading
        // syllable on ties, independent of the order of unrelated spellings.
        for rows in self
            .entries
            .chunk_by_mut(|a, b| a.key(strings) == b.key(strings))
        {
            rows.sort_unstable_by(|a, b| {
                a.cmp_priority(b, strings)
                    .then_with(|| b.ends(ends).cmp(a.ends(ends)))
            });
        }
        for (i, row) in self.entries.iter().enumerate() {
            let slot = bucket(row.key(strings).bytes());
            self.bucket_starts.resize(slot + 1, i as u32);
        }
        self.bucket_starts
            .resize(27 * 27 * 27 + 1, self.entries.len() as u32);
        self.entries.shrink_to_fit();
        self.strings.shrink_to_fit();
        self.ends.shrink_to_fit();
        (self.completions, self.abbrev, self.syllables) = thread::scope(|scope| {
            let abbrev = thread::Builder::new().spawn_scoped(scope, || self.build_abbrev())?;
            let syllables =
                thread::Builder::new().spawn_scoped(scope, || self.build_syllables())?;
            Ok::<_, io::Error>((
                self.build_completions(),
                abbrev.join().unwrap(),
                syllables.join().unwrap(),
            ))
        })?;
        Ok(self)
    }
    fn build_syllables(&self) -> Vec<SyllableNode> {
        let mut syllables = vec![SyllableNode::default()];
        for record in &self.entries {
            for syllable in record.entry(&self.strings, &self.ends).syllables() {
                let mut node = 0;
                for byte in syllable.bytes() {
                    let slot = usize::from(byte - b'a');
                    if syllables[node].next[slot] == 0 {
                        syllables[node].next[slot] = syllables.len() as u32;
                        syllables.push(SyllableNode::default());
                    }
                    node = syllables[node].next[slot] as usize;
                }
                syllables[node].done = true;
            }
        }
        syllables
    }
    fn build_completions(&self) -> Vec<Vec<u32>> {
        // Every length is a sorted index of just the words ending in a
        // partially typed final syllable. No need to repeat the prefix length.
        let lengths = |record: &Record| {
            let last = record
                .ends(&self.ends)
                .iter()
                .rev()
                .nth(1)
                .copied()
                .unwrap_or(0);
            usize::from(last) + 1..usize::from(record.key_len)
        };
        let mut sizes = Vec::new();
        for record in &self.entries {
            let range = lengths(record);
            if sizes.len() < range.end {
                sizes.resize(range.end, 0);
            }
            for size in &mut sizes[range] {
                *size += 1;
            }
        }
        let mut by_len: Vec<Vec<u32>> = sizes.into_iter().map(Vec::with_capacity).collect();
        for (index, record) in self.entries.iter().enumerate().rev() {
            for group in &mut by_len[lengths(record)] {
                group.push(index as u32);
            }
        }
        for (len, rows) in by_len.iter_mut().enumerate() {
            let prefix = |i: u32| &self.entries[i as usize].key(&self.strings)[..len];
            for group in rows.chunk_by_mut(|&a, &b| prefix(a) == prefix(b)) {
                group.sort_unstable_by(|&a, &b| {
                    self.entries[b as usize].cmp_priority(&self.entries[a as usize], &self.strings)
                });
            }
            rows.reverse();
        }
        by_len
    }
    fn build_abbrev(&self) -> Vec<u32> {
        let mut keys: Vec<_> = (0..self.entries.len() as u32)
            .map(|index| {
                let entry = self.entry(index);
                let mut initials = entry.initials();
                // Zero padding sorts a shorter abbreviation ahead of its extensions.
                let prefix =
                    u32::from_be_bytes(std::array::from_fn(|_| initials.next().unwrap_or(0)));
                (prefix, index)
            })
            .collect();
        keys.sort_unstable_by(|&(x, i), &(y, j)| {
            x.cmp(&y).then_with(|| {
                let (a, b) = (&self.entries[i as usize], &self.entries[j as usize]);
                if a.ends_len > 4 || b.ends_len > 4 {
                    let order = self.entry(i).initials().cmp(self.entry(j).initials());
                    if !order.is_eq() {
                        return order;
                    }
                }
                a.cmp_priority(b, &self.strings)
            })
        });
        let mut abbrev: Vec<_> = keys.into_iter().map(|(_, i)| i).collect();
        abbrev.shrink_to_fit();
        abbrev
    }
    fn entry(&self, index: u32) -> Entry<'_> {
        self.entries[index as usize].entry(&self.strings, &self.ends)
    }
    fn rows<'a>(&'a self, records: &'a [Record]) -> Rows<'a> {
        Rows {
            dictionary: self,
            records: records.iter(),
        }
    }
    pub(crate) fn exact(&self, key: &str) -> Rows<'_> {
        self.rows(&self.entries[self.exact_range(key)])
    }
    pub(crate) fn browsable(&self, syllable: &str) -> &[char] {
        self.browse.get(syllable).map_or(&[], Vec::as_slice)
    }
    /// Exact rows for a span starting at the input, plus whether any key has that prefix.
    pub(crate) fn exact_prefix(&self, key: &str) -> (Rows<'_>, bool) {
        let range = self.exact_range(key);
        let is_prefix = range.start < self.entries.len()
            && self.entries[range.start]
                .key(&self.strings)
                .starts_with(key);
        (self.rows(&self.entries[range]), is_prefix)
    }
    fn exact_range(&self, key: &str) -> Range<usize> {
        let parent = self.bucket_range(bucket(key.bytes()), 1);
        if key.len() < PREFIX_STRIDES.len() {
            return parent;
        }
        let range = equal_range(&self.entries[parent.clone()], |e| {
            e.key(&self.strings).cmp(key)
        });
        parent.start + range.start..parent.start + range.end
    }
    fn bucket_range(&self, start: usize, width: usize) -> Range<usize> {
        self.bucket_starts[start] as usize..self.bucket_starts[start + width] as usize
    }
    // Every row in parent shares the preceding depth bytes. Shorter exact keys
    // sort before extensions, so Option<byte> retains the existing key ordering.
    fn next_prefix_range(&self, parent: Range<usize>, depth: usize, byte: u8) -> Range<usize> {
        if let Some(&width) = PREFIX_STRIDES.get(depth) {
            let key = self.entries[parent.start].key(&self.strings);
            let start = bucket(key.bytes().take(depth).chain([byte]));
            return self.bucket_range(start, width);
        }
        let range = equal_range(&self.entries[parent.clone()], |entry| {
            entry
                .key(&self.strings)
                .as_bytes()
                .get(depth)
                .copied()
                .cmp(&Some(byte))
        });
        parent.start + range.start..parent.start + range.end
    }
    fn exact_prefix_rows(&self, range: Range<usize>, depth: usize) -> Rows<'_> {
        let rows = &self.entries[range];
        self.rows(&rows[..rows.partition_point(|entry| usize::from(entry.key_len) == depth)])
    }
    /// Visit every exact raw prefix reachable by inserting one lowercase byte.
    /// For 24 letters: at most 8474 range transitions and 8424 exact buckets.
    pub(crate) fn visit_missing_letter_prefixes(
        &self,
        key: &str,
        mut visit: impl FnMut(usize, usize, u8, Rows<'_>),
    ) {
        let mut parent = 0..self.entries.len();
        for p in 0..=key.len() {
            for to in b'a'..=b'z' {
                let mut branch = self.next_prefix_range(parent.clone(), p, to);
                if branch.is_empty() {
                    continue;
                }
                if p > 0 {
                    let rows = self.exact_prefix_rows(branch.clone(), p + 1);
                    if !rows.is_empty() {
                        visit(p, p, to, rows);
                    }
                }
                for end in p + 1..=key.len() {
                    branch = self.next_prefix_range(branch, end, key.as_bytes()[end - 1]);
                    if branch.is_empty() {
                        break;
                    }
                    let rows = self.exact_prefix_rows(branch.clone(), end + 1);
                    if !rows.is_empty() {
                        visit(end, p, to, rows);
                    }
                }
            }
            if p < key.len() {
                parent = self.next_prefix_range(parent, p, key.as_bytes()[p]);
                if parent.is_empty() {
                    break;
                }
            }
        }
    }
    pub(crate) fn completions(&self, prefix: &str) -> impl Iterator<Item = Entry<'_>> {
        let rows = self
            .completions
            .get(prefix.len())
            .map_or(&[][..], Vec::as_slice);
        let range = equal_range(rows, |&i| {
            self.entries[i as usize].key(&self.strings)[..prefix.len()].cmp(prefix)
        });
        rows[range].iter().map(|&index| self.entry(index))
    }
    /// Longest leading syllable, measured in bytes. Pinyin keys are ASCII.
    pub(crate) fn longest_syllable(&self, text: &str) -> Option<usize> {
        let mut node = 0;
        let mut best = None;
        for (index, byte) in text.bytes().enumerate() {
            node = self.syllables[node].next[usize::from(byte - b'a')] as usize;
            if node == 0 {
                break;
            }
            if self.syllables[node].done {
                best = Some(index + 1);
            }
        }
        best
    }
    pub(crate) fn by_initials<'a>(&'a self, initials: &[u8]) -> impl Iterator<Item = Entry<'a>> {
        let range = equal_range(&self.abbrev, |&index| {
            self.entry(index).initials().cmp(initials.iter().copied())
        });
        self.abbrev[range].iter().map(|&index| self.entry(index))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Table {
    Main,
    User,
    Browse,
}

fn read_file(
    path: &Path,
    table: Table,
    dictionary: &mut Dictionary,
) -> Result<(), DictionaryError> {
    let result = if table == Table::User {
        read_user(path, dictionary)
    } else {
        File::open(path)
            .map_err(DictionaryError::from)
            .and_then(|file| read(BufReader::new(file), table, dictionary))
    };
    result.map_err(|cause| DictionaryError::AtPath {
        path: path.to_owned(),
        cause: Box::new(cause),
    })
}

fn read_user(path: &Path, dictionary: &mut Dictionary) -> Result<(), DictionaryError> {
    // Checked before opening, so a FIFO cannot block startup.
    if !std::fs::metadata(path)?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "user dictionary must be a regular file",
        )
        .into());
    }
    let mut bytes = Vec::new();
    File::open(path)?
        .take(USER_MAX_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > USER_MAX_BYTES {
        return Err(
            io::Error::new(io::ErrorKind::InvalidData, "user dictionary exceeds 8 MiB").into(),
        );
    }
    read(bytes.as_slice(), Table::User, dictionary)
}

/// Rows of a Rime table after its `...` header terminator. Pure English words never
/// enter pinyin recall: public tables drop them, while a user table rejects them.
fn read(
    mut reader: impl BufRead,
    table: Table,
    dictionary: &mut Dictionary,
) -> Result<(), DictionaryError> {
    let mut row = String::new();
    let mut body = false;
    let mut count = 0;
    let mut line = 0;
    loop {
        row.clear();
        if reader.read_line(&mut row)? == 0 {
            break;
        }
        line += 1;
        if row.ends_with('\n') {
            row.pop();
            if row.ends_with('\r') {
                row.pop();
            }
        }
        let invalid = |detail: String| DictionaryError::InvalidRow { line, detail };
        if !body {
            body = row.trim() == "...";
            continue;
        }
        if row.trim().is_empty() || row.starts_with('#') {
            continue;
        }
        let record =
            parse_row(&row, &mut dictionary.strings, &mut dictionary.ends).map_err(invalid)?;
        let entry = record.entry(&dictionary.strings, &dictionary.ends);
        if table == Table::Browse || entry.text.bytes().all(|byte| byte.is_ascii_alphabetic()) {
            if table == Table::Browse {
                let mut chars = entry.text.chars();
                let character = chars.next().unwrap();
                if entry.ends.len() != 1 || chars.next().is_some() {
                    return Err(invalid("expected one character and one syllable".into()));
                }
                dictionary
                    .browse
                    .entry(entry.key.to_owned())
                    .or_default()
                    .push(character);
            } else if table == Table::User {
                return Err(invalid(
                    "English words are unsupported in user dictionaries".into(),
                ));
            }
            dictionary.strings.truncate(record.text_start as usize);
            dictionary.ends.truncate(record.ends_start as usize);
            continue;
        }
        if table == Table::User && entry.key.len() > USER_MAX_KEY_BYTES {
            return Err(invalid("user pinyin exceeds 128 bytes".into()));
        }
        if table == Table::User && count == USER_MAX_ENTRIES {
            return Err(invalid("user dictionary exceeds 10000 entries".into()));
        }
        dictionary
            .entries
            .len()
            .checked_add(1)
            .and_then(|len| u32::try_from(len).ok())
            .ok_or_else(|| invalid("dictionary exceeds 4294967295 entries".into()))?;
        dictionary.entries.push(record);
        count += 1;
    }
    if !body {
        return Err(
            io::Error::new(io::ErrorKind::InvalidData, "missing ... header terminator").into(),
        );
    }
    Ok(())
}

fn string_end(start: usize, extra: usize) -> Result<u32, &'static str> {
    u32::try_from(
        start
            .checked_add(extra)
            .ok_or("dictionary string pool length overflow")?,
    )
    .map_err(|_| "dictionary string pool exceeds 4294967295 bytes")
}

/// Text, whitespace-separated lowercase syllables and an optional nonnegative weight.
fn parse_row(row: &str, strings: &mut String, ends: &mut Vec<u16>) -> Result<Record, String> {
    let mut fields = row.split('\t');
    let (Some(text), Some(pinyin), weight, None) =
        (fields.next(), fields.next(), fields.next(), fields.next())
    else {
        return Err("expected two or three TSV columns".into());
    };
    if text.chars().any(char::is_control) {
        return Err("text contains a control character".into());
    }
    let text_start = string_end(strings.len(), 0)?;
    let key_start = string_end(strings.len(), text.len())?;
    strings.push_str(text);
    // Each syllable contributes at least one key byte, so the checked string
    // pool and key lengths also bound the syllable offset and count.
    let ends_start = ends.len() as u32;
    let mut key_len = 0;
    for syllable in pinyin.split_whitespace() {
        if !syllable.bytes().all(|byte| byte.is_ascii_lowercase()) {
            return Err(format!("invalid pinyin {syllable:?}"));
        }
        let key_end = string_end(strings.len(), syllable.len())?;
        key_len = u16::try_from(key_end - key_start).map_err(|_| "pinyin exceeds 65535 bytes")?;
        strings.push_str(syllable);
        ends.push(key_len);
    }
    if text.is_empty() || key_len == 0 {
        return Err("empty text or pinyin".into());
    }
    let weight = match weight {
        None | Some("") => 1.0,
        Some(weight) => weight
            .trim_end_matches('%')
            .parse::<f32>()
            .map_err(|_| format!("invalid weight {weight:?}"))?,
    };
    if !weight.is_finite() || weight < 0.0 {
        return Err("weight must be finite and nonnegative".into());
    }
    Ok(Record {
        text_start,
        key_start,
        key_len,
        ends_start,
        ends_len: (ends.len() - ends_start as usize) as u16,
        weight,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CandidateSource, Decoder, Session};
    use std::{io::Cursor, sync::Arc};

    fn read_table(reader: impl BufRead, user: bool) -> Result<Dictionary, DictionaryError> {
        let mut dictionary = Dictionary::empty();
        super::read(
            reader,
            if user { Table::User } else { Table::Main },
            &mut dictionary,
        )?;
        Ok(dictionary)
    }
    fn read_path(path: &Path, user: bool) -> Result<Dictionary, DictionaryError> {
        let mut dictionary = Dictionary::empty();
        super::read_file(
            path,
            if user { Table::User } else { Table::Main },
            &mut dictionary,
        )?;
        Ok(dictionary)
    }

    #[test]
    fn english_words_are_dropped_from_public_tables_and_rejected_from_user_tables() {
        let chinese = "...\n你\tni\t10\n公婆\tgong po\t30\nB站\tbi zhan\t40\n";
        let public = Dictionary::from_rime_reader(Cursor::new(format!(
            "{chinese}GPU\tgpu\t100\nRust\trust\t100\n"
        )))
        .unwrap();
        assert_eq!(public.len(), 3);
        for row in ["Rust\trust", "GPU\tgpu", "abc\ta b c"] {
            let error = read_table(Cursor::new(format!("...\n{row}\n")), true).unwrap_err();
            assert!(
                matches!(error, DictionaryError::InvalidRow { line: 2, ref detail }
                    if detail.contains("English words are unsupported")),
                "{error}"
            );
        }
        let digits = read_table(Cursor::new("...\n123\tyi er san\n"), true).unwrap();
        assert_eq!(digits.entry(0).text, "123");
    }

    #[test]
    fn table_validation_keeps_user_limits_and_original_io_causes() {
        for user in [false, true] {
            for row in [
                "你\tNI",
                "你\tni\tNaN",
                "你\tni\t-1",
                "你\tni\t1\textra",
                "你\0\tni",
            ] {
                assert!(
                    matches!(
                        read_table(Cursor::new(format!("...\n{row}\n")), user),
                        Err(DictionaryError::InvalidRow { line: 2, .. })
                    ),
                    "{row:?}, user={user}"
                );
            }
            assert!(read_table(Cursor::new("no header\n你\tni\n"), user).is_err());
        }
        assert!(read_table(Cursor::new("...\n"), true).unwrap().is_empty());
        assert!(matches!(
            Dictionary::from_rime_reader(Cursor::new("...\n")),
            Err(DictionaryError::Empty)
        ));
        let max_key = format!("...\n词\t{}\n", "a".repeat(USER_MAX_KEY_BYTES));
        assert_eq!(read_table(Cursor::new(&max_key), true).unwrap().len(), 1);
        let too_long = format!("...\n词\t{}\n", "a".repeat(USER_MAX_KEY_BYTES + 1));
        assert!(read_table(Cursor::new(too_long), true).is_err());
        let max_rows = format!("...\n{}", "词\tni\n".repeat(USER_MAX_ENTRIES));
        assert_eq!(
            read_table(Cursor::new(&max_rows), true).unwrap().len(),
            USER_MAX_ENTRIES
        );
        assert!(read_table(Cursor::new(max_rows + "词\tni\n"), true).is_err());

        let error = read_table(Cursor::new(b"...\n\xff"), false).unwrap_err();
        let cause = std::error::Error::source(&error).unwrap();
        assert_eq!(
            cause.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn pooled_rows_preserve_unicode_syllabifications_and_weight_bits() {
        let dictionary = Dictionary::from_rime_reader(Cursor::new(
            "...\r\n西安\txi an\t1.125\r\n西安\txi an\t2.25\r\n西安\txian\t2.25\r\n先\txian\t-0.0\r\n",
        )).unwrap();
        assert_eq!(dictionary.len(), 3);
        let mut rows: Vec<_> = dictionary
            .exact("xian")
            .map(|entry| (entry.text, entry.ends.to_vec(), entry.weight.to_bits()))
            .collect();
        rows.sort();
        let mut expected = vec![
            ("西安", vec![2, 4], 2.25f32.to_bits()),
            ("西安", vec![4], 2.25f32.to_bits()),
            ("先", vec![4], (-0.0f32).to_bits()),
        ];
        expected.sort();
        assert_eq!(rows, expected);
        for row in ["GPU\tGPU", "Rust\trust\tNaN"] {
            assert!(matches!(
                Dictionary::from_rime_reader(Cursor::new(format!("...\n{row}\n"))),
                Err(DictionaryError::InvalidRow { line: 2, .. })
            ));
        }
    }

    #[test]
    fn short_and_final_prefixes_keep_exact_priority_and_partial_matches_separate() {
        let dictionary = Dictionary::from_rime_reader(Cursor::new(
            "...\n甲\ta\n乙\taa\n丙\taaaa\n丁\tzzza\n甲\tzzz\t1\n乙\tzzz\t2\n甲\tzzz\t2\n丙\tzzz\t3\n",
        )).unwrap();
        let query = |key: &str| {
            let (rows, prefix) = dictionary.exact_prefix(key);
            (rows.map(|e| e.text).collect::<Vec<_>>(), prefix)
        };
        assert_eq!(query("a"), (vec!["甲"], true));
        assert_eq!(query("aa"), (vec!["乙"], true));
        assert_eq!(query("aaa"), (vec![], true));
        assert_eq!(query("aaaaa"), (vec![], false));
        assert_eq!(query("zz"), (vec![], true));
        assert_eq!(query("zzz"), (vec!["丙", "乙", "甲"], true));
        assert_eq!(query("zzza"), (vec!["丁"], true));
        assert_eq!(query("zzzz"), (vec![], false));
    }

    #[test]
    fn prefix_indexes_preserve_syllable_boundaries_and_full_initials() {
        let dictionary = Dictionary::from_rime_reader(Cursor::new(
            "...\n甲\ta b c de\t2\n乙\ta b c def\t3\n丙\ta b c d ef\t4\n丁\ta b c d fg\t5\n戊\ta b c de fg\t6\n",
        )).unwrap();
        let completed = |key: &str| {
            dictionary
                .completions(key)
                .map(|e| e.text)
                .collect::<Vec<_>>()
        };
        assert_eq!(completed("abcd"), ["乙", "甲"]);
        assert_eq!(completed("abcde"), ["丙", "乙"]);
        assert_eq!(completed("abcdef"), ["戊"]);
        let abbreviated = |key: &[u8]| {
            dictionary
                .by_initials(key)
                .map(|e| e.text)
                .collect::<Vec<_>>()
        };
        assert_eq!(abbreviated(b"abcd"), ["乙", "甲"]);
        assert_eq!(abbreviated(b"abcde"), ["丙"]);
        assert_eq!(abbreviated(b"abcdf"), ["戊", "丁"]);
    }

    #[test]
    fn pool_offsets_and_pinyin_length_reject_overflow() {
        assert_eq!(string_end(u32::MAX as usize - 1, 1), Ok(u32::MAX));
        assert!(string_end(u32::MAX as usize, 1).is_err());
        assert!(string_end(usize::MAX, 1).is_err());
        let longest = "a".repeat(usize::from(u16::MAX));
        let dictionary = read_table(Cursor::new(format!("...\n词\t{longest}\n")), false).unwrap();
        assert_eq!(dictionary.entry(0).ends, &[u16::MAX]);
        let error = read_table(Cursor::new(format!("...\n词\t{longest}a\n")), false).unwrap_err();
        assert!(
            matches!(error, DictionaryError::InvalidRow { line: 2, ref detail }
            if detail == "pinyin exceeds 65535 bytes")
        );
    }

    #[test]
    fn user_dictionary_merge_preserves_partial_selection_and_completion() {
        let directory =
            std::env::temp_dir().join(format!("yanliu-user-dictionary-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        for name in [
            "8105.dict.yaml",
            "base.dict.yaml",
            "ext.dict.yaml",
            "41448.dict.yaml",
        ] {
            std::fs::write(directory.join(name), "...\n你\tni\t1\n").unwrap();
        }
        let user = directory.join("user.dict.yaml");
        std::fs::write(&user, "...\n砚流\tyan liu\t10\n砚流\tyan liu\t20\n").unwrap();
        let dictionary = Dictionary::load_dir(&directory, Some(&user)).unwrap();
        assert_eq!(dictionary.len(), 2);
        assert_eq!(dictionary.exact("yanliu").next().unwrap().weight, 20.0);
        let decoder = Arc::new(Decoder::new(dictionary));
        let mut session = Session::new(Arc::clone(&decoder), None);
        session.insert("yan'liu'ni").unwrap();
        let index = session
            .candidates()
            .iter()
            .position(|c| c.text == "砚流")
            .unwrap();
        let candidate = &session.candidates()[index];
        assert_eq!(candidate.consumed, 8);
        assert_eq!(candidate.source, CandidateSource::ExactDictionary);
        assert_eq!(session.select(index).as_deref(), Some("砚流"));
        assert_eq!(session.input(), "ni");
        let mut session = Session::new(decoder, None);
        session.insert("yanli").unwrap();
        let candidate = session
            .candidates()
            .iter()
            .find(|c| c.text == "砚流")
            .unwrap();
        assert_eq!(candidate.consumed, 5);
        assert_eq!(candidate.source, CandidateSource::Completion);
        assert!(!session.candidates().iter().any(|c| c.text == "砚流"
            && c.consumed == 5
            && c.source != CandidateSource::Completion));
        // Public tables name the failing file too.
        let base = directory.join("base.dict.yaml");
        std::fs::write(&base, "...\n你\tNI\n").unwrap();
        let error = Dictionary::load_dir(&directory, None)
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with(&base.display().to_string()) && error.contains("line 2"),
            "{error}"
        );
        std::fs::write(&user, vec![b'#'; USER_MAX_BYTES as usize + 1]).unwrap();
        assert!(
            read_path(&user, true)
                .unwrap_err()
                .to_string()
                .contains("exceeds 8 MiB")
        );
        let error = read_path(&directory.join("missing.dict.yaml"), true).unwrap_err();
        let cause = std::error::Error::source(&error).unwrap();
        let cause = cause.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(cause.kind(), io::ErrorKind::NotFound);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn missing_letter_prefixes_match_exhaustive_exact_buckets() {
        let d = Dictionary::from_rime_reader(Cursor::new(
            "...\n甲\ta\t1\n乙\ta b\t2\n丙\ta b c\t3\n丁\tb a c\t4\n戊\tc a b\t5\n己\ta b\t6\n庚\tx b c d\t7\n辛\ta x b c\t8\n",
        ))
        .unwrap();
        for key in ["a", "ab", "bc", "xbc", "abc", "zz", "bcd"] {
            let mut actual = Vec::new();
            d.visit_missing_letter_prefixes(key, |end, p, to, rows| {
                for row in rows {
                    actual.push((end, p, to, row.text.to_string()));
                }
            });
            let mut expected = Vec::new();
            for end in 1..=key.len() {
                for p in 0..=end {
                    for to in b'a'..=b'z' {
                        let mut changed = key[..end].to_owned();
                        changed.insert(p, char::from(to));
                        for row in d.exact(&changed) {
                            expected.push((end, p, to, row.text.to_string()));
                        }
                    }
                }
            }
            actual.sort();
            expected.sort();
            assert_eq!(actual, expected, "{key}");
        }
    }
}
