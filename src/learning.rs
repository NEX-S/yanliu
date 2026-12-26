//! Explicit-choice counts, optional contextual parameters and their single persistence owner.
use crate::{
    Candidate, CandidateSource,
    decoder::{MAX_INPUT_BYTES, is_input_byte},
};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread,
    time::Duration,
};

const VERSION: u32 = 1;
const MAX_ROWS: usize = 4096;
const RECALL_LIMIT: usize = 8;
const FEATURES: usize = 4096;
const WEIGHT_LIMIT: f32 = 8.0;
const SAVE_DELAY: Duration = Duration::from_millis(250);

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    input: String,
    text: String,
    count: u32,
}

impl Row {
    fn key(&self) -> (&str, &str) {
        (&self.input, &self.text)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    version: u32,
    // The persisted order also serves as a borrowed-key index for per-key lookups.
    rows: Vec<Row>,
    adapter: Option<Vec<f32>>,
    updates: u64,
}

struct State {
    snapshot: Snapshot,
    revision: u64,
    stopped: bool,
}

impl Snapshot {
    fn empty() -> Self {
        Self {
            version: VERSION,
            rows: Vec::new(),
            adapter: None,
            updates: 0,
        }
    }

    fn find(&self, input: &str, text: &str) -> Result<usize, usize> {
        self.rows
            .binary_search_by(|row| row.key().cmp(&(input, text)))
    }

    fn count(&self, input: &str, text: &str) -> Option<u32> {
        self.find(input, text).ok().map(|i| self.rows[i].count)
    }

    fn choices<'a>(&'a self, input: &'a str) -> impl Iterator<Item = &'a Row> {
        let start = self.rows.partition_point(|r| r.input.as_str() < input);
        self.rows[start..]
            .iter()
            .take_while(move |r| r.input == input)
    }

    // Shared buckets must not transfer corrections to unconfirmed pinyin.
    fn parameters(&self, input: &str) -> Option<&[f32]> {
        let adapter = self.adapter.as_deref()?;
        self.choices(input).next()?;
        Some(adapter)
    }

    fn record_count(&mut self, input: &str, text: &str) {
        let mut slot = match self.find(input, text) {
            Ok(i) => {
                self.rows[i].count = self.rows[i].count.saturating_add(1);
                return;
            }
            Err(i) => i,
        };
        if self.rows.len() == MAX_ROWS {
            // The first minimum is the smallest key among tied rows.
            let (victim, _) = self
                .rows
                .iter()
                .enumerate()
                .min_by_key(|(_, r)| r.count)
                .unwrap();
            self.rows.remove(victim);
            slot -= usize::from(victim < slot);
        }
        self.rows.insert(
            slot,
            Row {
                input: input.to_owned(),
                text: text.to_owned(),
                count: 1,
            },
        );
    }
}

/// Preferences shared by every session; `contextual` applies and updates the personal parameters.
pub struct Learning {
    contextual: bool,
    state: Mutex<State>,
    ready: Condvar,
}

impl Learning {
    fn with_snapshot(contextual: bool, snapshot: Snapshot) -> Self {
        Self {
            contextual,
            state: Mutex::new(State {
                snapshot,
                revision: 0,
                stopped: false,
            }),
            ready: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("learning state poisoned")
    }

    pub(crate) fn contextual(&self) -> bool {
        self.contextual
    }

    /// Recall previously confirmed raw prefixes without changing dictionary candidate identities.
    pub(crate) fn recall(&self, input: &str, candidates: &[Candidate]) -> Vec<Candidate> {
        let state = &self.lock().snapshot;
        if state.rows.is_empty() {
            return Vec::new();
        }
        let mut rows = Vec::new();
        for consumed in 1..=input.len() {
            if input.as_bytes().get(consumed) == Some(&b'\'') {
                continue;
            }
            let prefix = &input[..consumed];
            if input.len() != 1 && crate::decoder::single_initial(prefix) {
                continue;
            }
            for row in state.choices(prefix) {
                // In particular, a matching Completion must keep its untyped-text semantics.
                if !candidates
                    .iter()
                    .any(|c| c.consumed == consumed && c.text == row.text)
                {
                    rows.push(row);
                }
            }
        }
        let class = |row: &Row| {
            if row.input.len() == input.len() {
                2
            } else if row.input.ends_with('\'') {
                1
            } else {
                0
            }
        };
        rows.sort_unstable_by(|a, b| {
            class(b)
                .cmp(&class(a))
                .then(b.input.len().cmp(&a.input.len()))
                .then(b.count.cmp(&a.count))
                .then_with(|| a.text.cmp(&b.text))
        });
        rows.into_iter()
            .take(RECALL_LIMIT)
            .map(|row| Candidate {
                text: row.text.clone(),
                consumed: row.input.len(),
                source: CandidateSource::User,
                score: (row.count as f32).ln_1p() / 14.0 - 2.0,
            })
            .collect()
    }

    /// Explicit-choice counts for the raw input each candidate consumes. A Completion contains
    /// untyped text, so no recorded choice applies to it.
    pub(crate) fn counts<'a>(
        &self,
        input: &str,
        candidates: impl IntoIterator<Item = &'a Candidate>,
    ) -> Vec<u32> {
        let state = &self.lock().snapshot;
        candidates
            .into_iter()
            .map(|c| {
                if c.source == CandidateSource::Completion {
                    return 0;
                }
                state.count(&input[..c.consumed], &c.text).unwrap_or(0)
            })
            .collect()
    }

    pub(crate) fn personal_scores<'a>(
        &self,
        input: &str,
        context: &str,
        candidates: impl IntoIterator<Item = &'a Candidate>,
    ) -> Vec<f32> {
        let candidates = candidates.into_iter();
        if self.lock().snapshot.parameters(input).is_none() {
            return candidates.map(|_| 0.0).collect();
        }
        let rows: Vec<_> = candidates
            .map(|c| features(&input[..c.consumed], context, &c.text, None))
            .collect();
        // A concurrent choice may evict this input during feature work.
        let state = &self.lock().snapshot;
        let Some(adapter) = state.parameters(input) else {
            return vec![0.0; rows.len()];
        };
        rows.iter()
            .map(|row| personal_score(adapter, row))
            .collect()
    }

    /// Record an explicit choice. Returns false once persistence has stopped, so the caller does
    /// not commit a choice that can no longer be saved.
    pub(crate) fn record_choice(
        &self,
        input: &str,
        context: &str,
        candidates: &[Candidate],
        selected: usize,
        joined: Option<(&str, &str)>,
        prior: Option<&[(usize, f32)]>,
    ) -> bool {
        let chosen = &candidates[selected];
        if chosen.source == CandidateSource::Completion {
            return true;
        }
        let raw = &input[..chosen.consumed];
        // Only candidates shown above the choice for the same raw input and correction class were
        // passed over in its favour.
        let rejected = |i: usize| i < selected && candidates[i].competes_with(chosen, raw);
        let learn_context = self.contextual && selected > 0;
        let prior = prior
            .filter(|_| learn_context && chosen.converts(input) && !chosen.source.is_correction())
            .and_then(|prior| {
                let selected_row = prior.iter().position(|&(i, _)| i == selected)?;
                if !prior.iter().any(|&(i, _)| rejected(i)) {
                    return None;
                }
                let mut rows = Vec::with_capacity(prior.len());
                for &(index, _) in prior {
                    let mut contextual = Vec::new();
                    let forward =
                        features(raw, context, &candidates[index].text, Some(&mut contextual));
                    rows.push((forward, contextual));
                }
                Some((prior, selected_row, rows))
            });
        let mut change = None;
        if learn_context && prior.is_none() {
            let rivals: Vec<_> = (0..selected).filter(|&i| rejected(i)).collect();
            if !rivals.is_empty() {
                // Without model feedback the entire update is independent of the shared state.
                let mut delta = vec![0.0; FEATURES];
                for (index, value) in features(raw, context, &chosen.text, None) {
                    delta[index] += 0.5 * value;
                }
                let rate = 0.5 / rivals.len() as f32;
                for rival in rivals {
                    for (index, value) in features(raw, context, &candidates[rival].text, None) {
                        delta[index] -= rate * value;
                    }
                }
                change = Some(delta);
            }
        }

        let mut state = self.lock();
        if state.stopped {
            return false;
        }
        let snapshot = &mut state.snapshot;
        snapshot.record_count(raw, &chosen.text);
        if let Some((raw, text)) = joined {
            snapshot.record_count(raw, text);
        }
        if let Some((prior, selected_row, prior_rows)) = &prior {
            let personal: Vec<f32> = prior_rows
                .iter()
                .map(|(forward, _)| {
                    snapshot
                        .adapter
                        .as_ref()
                        .map_or(0.0, |adapter| personal_score(adapter, forward))
                })
                .collect();
            let counts: Vec<_> = prior
                .iter()
                .map(|&(index, _)| snapshot.count(raw, &candidates[index].text).unwrap_or(0))
                .collect();
            // A recorded full choice participates as a User candidate on the next ranking.
            let (scores, _, margin) = crate::model::fuse_scores(
                candidates,
                context,
                prior,
                &personal,
                &counts,
                &CandidateSource::User,
                chosen.score,
            );
            let (opponent, rival) = scores
                .iter()
                .enumerate()
                .filter(|(_, score)| rejected(score.index))
                .max_by(|(_, a), (_, b)| a.total.total_cmp(&b.total))
                .expect("a rejected candidate has a prior");
            let loss = margin + rival.total - scores[*selected_row].total;
            if loss > 0.0 {
                let (selected_features, selected_context) = &prior_rows[*selected_row];
                let (opponent_features, opponent_context) = &prior_rows[opponent];
                let direction = difference(selected_features, opponent_features);
                let mut delta = difference(selected_context, opponent_context);
                let slope: f32 = direction.iter().zip(&delta).map(|(d, q)| d * q).sum();
                let norm_context: f32 = delta.iter().map(|value| value * value).sum();
                if slope > 0.0 && norm_context > 0.0 {
                    let norm_direction: f32 = direction.iter().map(|value| value * value).sum();
                    let rate = (loss / slope).min(0.5 * (norm_direction / norm_context).sqrt());
                    for value in &mut delta {
                        *value *= rate;
                    }
                    change = Some(delta);
                }
            }
        }
        if let Some(change) = change {
            let adapter = snapshot.adapter.get_or_insert_with(|| vec![0.0; FEATURES]);
            for (weight, change) in adapter.iter_mut().zip(change) {
                *weight = (*weight + change).clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT);
            }
            snapshot.updates = snapshot.updates.saturating_add(1);
        }
        state.revision += 1;
        drop(state);
        self.ready.notify_one();
        true
    }
}

fn personal_score(adapter: &[f32], row: &[(usize, f32)]) -> f32 {
    row.iter()
        .map(|&(index, value)| adapter[index] * value)
        .sum()
}

fn difference(chosen: &[(usize, f32)], rival: &[(usize, f32)]) -> Vec<f32> {
    let mut delta = vec![0.0; FEATURES];
    for &(index, value) in chosen {
        delta[index] += value;
    }
    for &(index, value) in rival {
        delta[index] -= value;
    }
    delta
}

fn hash(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf29ce484222325, |value, byte| {
        (value ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn hash_chars(text: &[char]) -> u64 {
    hash(text.iter().flat_map(|ch| (*ch as u32).to_le_bytes()))
}

fn grams(text: &[char], maximum: usize) -> impl Iterator<Item = u64> {
    (1..=maximum.min(text.len())).flat_map(move |length| text.windows(length).map(hash_chars))
}

/// Signed hashing preserves raw ASCII identity and bounds the feature vector. Stored parameters
/// are indexed by these features, so any change here invalidates every persisted adapter.
fn features(
    input: &str,
    context: &str,
    text: &str,
    context_out: Option<&mut Vec<(usize, f32)>>,
) -> Vec<(usize, f32)> {
    let input: Vec<char> = input.chars().collect();
    let text: Vec<char> = text.chars().collect();
    let mut context: Vec<char> = context.chars().rev().take(32).collect();
    context.reverse();
    let input_id = hash_chars(&input);
    let text_id = hash_chars(&text);
    let context_id = hash_chars(&context[context.len().saturating_sub(8)..]);
    let mut values = [0.0_f32; FEATURES];
    let mut context_values = context_out.as_ref().map(|_| vec![0.0_f32; FEATURES]);
    let mut add = |family: u8, left: u64, right: u64| {
        let value = hash(
            [family]
                .into_iter()
                .chain(left.to_le_bytes())
                .chain(right.to_le_bytes()),
        );
        let index = value as usize % FEATURES;
        let sign = if value >> 63 == 0 { 1.0 } else { -1.0 };
        values[index] += sign;
        if let Some(values) = &mut context_values
            && matches!(family, 2 | 5 | 6)
        {
            values[index] += sign;
        }
    };
    for gram in grams(&input, 3) {
        add(0, gram, 0);
        add(3, gram, text_id);
    }
    for gram in grams(&text, 3) {
        add(1, gram, 0);
        add(4, input_id, gram);
        if !context.is_empty() {
            add(6, context_id, gram);
        }
    }
    for gram in grams(&context, 2) {
        add(2, gram, 0);
        // Pair grams with phrase identity instead of a quadratic gram cross product.
        add(5, gram, text_id);
    }
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    // Context contributions share the full forward norm and the existing weight buckets.
    let normalized = |values: &[f32]| {
        values
            .iter()
            .enumerate()
            .filter(|&(_, &value)| value != 0.0)
            .map(|(index, &value)| (index, value / norm))
            .collect()
    };
    if let Some((output, contextual)) = context_out.zip(context_values) {
        *output = normalized(&contextual);
    }
    normalized(&values)
}

impl Snapshot {
    /// The snapshot is an external file that may be damaged; validate it once here.
    fn load(path: &Path) -> io::Result<Self> {
        let invalid = |reason: &str| io::Error::new(io::ErrorKind::InvalidData, reason);
        let read = || -> io::Result<Self> {
            match fs::metadata(path) {
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Self::empty()),
                Err(error) => return Err(error),
                // Opening a FIFO would block startup.
                Ok(metadata) if !metadata.is_file() => {
                    return Err(invalid("must be a regular file"));
                }
                Ok(_) => {}
            }
            fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
            let mut snapshot: Self = serde_json::from_slice(&fs::read(path)?)?;
            if snapshot.version != VERSION {
                return Err(invalid("unsupported version"));
            }
            if snapshot.adapter.as_ref().is_some_and(|adapter| {
                adapter.len() != FEATURES
                    || !adapter.iter().all(|weight| weight.abs() <= WEIGHT_LIMIT)
            }) {
                return Err(invalid("invalid context model"));
            }
            if snapshot.rows.len() > MAX_ROWS {
                return Err(invalid("too many learning rows"));
            }
            for row in &snapshot.rows {
                if row.input.is_empty()
                    || row.input.len() > MAX_INPUT_BYTES
                    || !row.input.bytes().all(is_input_byte)
                    || row.text.is_empty()
                    || row.count == 0
                {
                    return Err(invalid("invalid learning row"));
                }
            }
            let rows = &mut snapshot.rows;
            rows.sort_unstable_by(|a, b| a.key().cmp(&b.key()));
            if rows.windows(2).any(|pair| pair[0].key() == pair[1].key()) {
                return Err(invalid("duplicate learning row"));
            }
            Ok(snapshot)
        };
        read().map_err(|error| at("load learning snapshot", path, error))
    }
}

fn at(operation: &str, path: &Path, error: io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!("{operation} {}: {error}", path.display()),
    )
}

/// Atomically replace the snapshot. Callers hold the directory lock, so one temporary name suffices.
fn write_snapshot(path: &Path, snapshot: &Snapshot) -> io::Result<()> {
    let temporary = path.with_extension("json.tmp");
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&temporary)?;
        file.write_all(&serde_json::to_vec(snapshot)?)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        File::open(
            path.parent()
                .expect("snapshot is inside the state directory"),
        )?
        .sync_all()
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map_err(|error| at("save learning snapshot", path, error))
}

fn lock_directory(directory: &Path) -> io::Result<File> {
    fs::create_dir_all(directory)
        .and_then(|()| fs::set_permissions(directory, fs::Permissions::from_mode(0o700)))
        .map_err(|error| at("create learning directory", directory, error))?;
    let path = directory.join("learning.lock");
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(&path)
        .map_err(|error| at("open learning lock", &path, error))?;
    lock.try_lock().map_err(|error| {
        io::Error::other(format!(
            "lock learning state {}: {error}; stop yanliu-ibus and retry",
            path.display()
        ))
    })?;
    Ok(lock)
}

// Unlock explicitly: a child forked by another thread may briefly share the descriptor.
fn unlock(lock: File, directory: &Path) -> io::Result<()> {
    lock.unlock().map_err(|error| {
        at(
            "unlock learning state",
            &directory.join("learning.lock"),
            error,
        )
    })
}

/// Read the persisted preferences with the same validation as service startup.
pub fn list(directory: &Path) -> io::Result<serde_json::Value> {
    let path = directory.join("learning.json");
    let state = Snapshot::load(&path)?;
    Ok(serde_json::json!({
        "path": path,
        "rows": state.rows,
        "context_model": {
            "updates": state.updates,
            "parameters": state.adapter.map_or(0, |adapter| adapter.len()),
        },
    }))
}

/// Replace even a damaged snapshot, excluding any live persistence owner.
pub fn clear(directory: &Path) -> io::Result<()> {
    let lock = lock_directory(directory)?;
    write_snapshot(&directory.join("learning.json"), &Snapshot::empty())?;
    unlock(lock, directory)
}

pub fn state_directory() -> io::Result<PathBuf> {
    if let Some(path) = std::env::var_os("XDG_STATE_HOME").map(PathBuf::from)
        && path.is_absolute()
    {
        return Ok(path.join("yanliu"));
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "absolute HOME required for learning state",
            )
        })?;
    Ok(home.join(".local/state/yanliu"))
}

/// Exclusively owns the state directory and saves the shared state shortly after each change.
pub struct LearningWriter {
    pub learning: Arc<Learning>,
    thread: Option<thread::JoinHandle<io::Result<()>>>,
}

impl LearningWriter {
    pub fn start(
        directory: &Path,
        contextual: bool,
        failure: impl FnOnce(String) + Send + 'static,
    ) -> io::Result<Self> {
        let lock = lock_directory(directory)?;
        let directory = directory.to_owned();
        let path = directory.join("learning.json");
        let learning = Arc::new(Learning::with_snapshot(contextual, Snapshot::load(&path)?));
        let shared = learning.clone();
        let thread = thread::Builder::new()
            .name("yanliu-learning".into())
            .spawn(move || {
                let result = persist(&shared, &path).and(unlock(lock, &directory));
                if let Err(error) = &result {
                    shared.lock().stopped = true;
                    failure(format!("learning writer: {error}"));
                }
                result
            })?;
        Ok(Self {
            learning,
            thread: Some(thread),
        })
    }

    /// Save any remaining change and stop; later choices are refused.
    pub fn finish(&mut self) -> io::Result<()> {
        let Some(thread) = self.thread.take() else {
            return Ok(());
        };
        self.learning.lock().stopped = true;
        self.learning.ready.notify_one();
        thread
            .join()
            .map_err(|_| io::Error::other("learning writer panicked"))?
    }
}

impl Drop for LearningWriter {
    fn drop(&mut self) {
        // Failures were already reported through the writer's failure callback.
        let _ = self.finish();
    }
}

fn persist(learning: &Learning, path: &Path) -> io::Result<()> {
    let mut saved = 0;
    loop {
        let state = learning
            .ready
            .wait_while(learning.lock(), |state| {
                state.revision == saved && !state.stopped
            })
            .expect("learning state poisoned");
        if state.revision == saved {
            return Ok(());
        }
        // Merge a burst of choices into one save unless shutting down.
        let (state, _) = learning
            .ready
            .wait_timeout_while(state, SAVE_DELAY, |state| !state.stopped)
            .expect("learning state poisoned");
        saved = state.revision;
        let snapshot = state.snapshot.clone();
        drop(state);
        write_snapshot(path, &snapshot)?;
    }
}

#[cfg(test)]
mod tests;
