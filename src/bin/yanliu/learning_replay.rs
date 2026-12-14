//! Explicit public corrections in a newly created state, never the desktop's preferences.
use super::{CandidateReport, Scoring, refine, type_input, write_report};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeSet,
    fs::{self, DirBuilder, File},
    io::{self, BufRead, BufReader, ErrorKind, Write},
    os::unix::fs::DirBuilderExt,
    path::{Component, Path, PathBuf},
    sync::Arc,
};
use yanliu::{Decoder, Session, learning::LearningWriter, model::Model};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    text: String,
    consumed: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    id: String,
    input: String,
    #[serde(default)]
    context: String,
    select: Option<Selection>,
    selects: Option<Vec<Selection>>,
}

impl Case {
    fn choices(&self) -> &[Selection] {
        self.selects.as_deref().unwrap_or(self.select.as_slice())
    }
}

#[derive(Serialize, PartialEq)]
struct RankedCandidate {
    before_rank: Option<usize>,
    #[serde(flatten)]
    candidate: CandidateReport,
}

#[derive(Serialize)]
struct Commit {
    consumed: usize,
    remaining_input: String,
    text: String,
}

#[derive(Serialize)]
struct Row<'a> {
    after: Scoring<RankedCandidate>,
    before: Scoring<RankedCandidate>,
    context: &'a str,
    id: &'a str,
    input: &'a str,
    selection: Option<Commit>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    selections: Vec<Commit>,
}

#[derive(Serialize, PartialEq)]
struct Query<'a> {
    context: &'a str,
    input: &'a str,
    result: Scoring<RankedCandidate>,
}

#[derive(Serialize)]
struct Report<'a> {
    before_reload: Vec<Query<'a>>,
    format: &'static str,
    reload_preserved_rankings: bool,
    reload_preserved_snapshot: bool,
    reloaded: Vec<Query<'a>>,
    rows: Vec<Row<'a>>,
    state_dir: &'a Path,
}

fn query(
    case: &Case,
    decoder: &Arc<Decoder>,
    writer: &LearningWriter,
    model: &mut Model,
) -> super::Result<(Session, Scoring<RankedCandidate>)> {
    let mut session = Session::new(decoder.clone(), Some(writer.learning.clone()));
    type_input(&mut session, &case.context, &case.input)?;
    let (before, promotion) = refine(&mut session, decoder, model, <[_]>::to_vec)?;
    session.browse();
    let candidates = session
        .candidates()
        .iter()
        .map(|candidate| RankedCandidate {
            before_rank: before.iter().position(|c| c == candidate).map(|i| i + 1),
            candidate: candidate.into(),
        })
        .collect();
    let result = Scoring {
        candidates,
        promotion,
    };
    Ok((session, result))
}

fn read_cases(data: &Path) -> super::Result<Vec<Case>> {
    let mut cases = Vec::new();
    let mut ids = BTreeSet::new();
    for (index, line) in BufReader::new(File::open(data)?).lines().enumerate() {
        let case: Case = serde_json::from_str(&line?)
            .map_err(|error| format!("{}:{}: {error}", data.display(), index + 1))?;
        if case.id.is_empty()
            || !ids.insert(case.id.clone())
            || case.input.is_empty()
            || !case
                .input
                .bytes()
                .all(|b| b.is_ascii_alphabetic() || b == b'\'')
        {
            return Err(format!(
                "{}:{}: nonempty unique id, ASCII pinyin and valid selection required",
                data.display(),
                index + 1
            )
            .into());
        }
        if case.select.is_some() && case.selects.is_some() {
            return Err(format!("{}: select and selects are mutually exclusive", case.id).into());
        }
        if case.selects.as_ref().is_some_and(Vec::is_empty) {
            return Err(format!("{}: selects must not be empty", case.id).into());
        }
        let mut remaining = case.input.len();
        for (step, choice) in case.choices().iter().enumerate() {
            if choice.text.is_empty() || choice.consumed == 0 || choice.consumed > remaining {
                return Err(format!(
                    "{}: selection step {} has invalid text or consumed bytes",
                    case.id,
                    step + 1
                )
                .into());
            }
            remaining -= choice.consumed;
        }
        cases.push(case);
    }
    if cases.is_empty() {
        return Err("learning replay requires at least one case".into());
    }
    Ok(cases)
}

fn destination(path: &Path, missing_name: &'static str) -> super::Result<PathBuf> {
    // Resolve an existing parent before creating anything; symlinks cannot redirect this run
    // into the system learning directory, and an existing state is never accepted.
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Ok(parent
        .canonicalize()?
        .join(path.file_name().ok_or(missing_name)?))
}

fn system_directory() -> super::Result<PathBuf> {
    let system = yanliu::learning::state_directory()?;
    let mut ancestor = system.as_path();
    let system = loop {
        match ancestor.canonicalize() {
            Ok(path) => break path.join(system.strip_prefix(ancestor)?),
            Err(error) if error.kind() == ErrorKind::NotFound => {
                ancestor = ancestor
                    .parent()
                    .expect("the absolute system state path has a root");
            }
            Err(error) => return Err(error.into()),
        }
    };
    let mut normalized_system = PathBuf::new();
    for component in system.components() {
        if component == Component::ParentDir {
            normalized_system.pop();
        } else {
            normalized_system.push(component);
        }
    }
    Ok(normalized_system)
}

pub fn run(
    data: &Path,
    state_dir: &Path,
    output: &Path,
    decoder: &Arc<Decoder>,
    mut model: Model,
) -> super::Result<()> {
    let cases = read_cases(data)?;
    let directory = destination(state_dir, "state directory needs a name")?;
    let output = destination(output, "output needs a filename")?;
    let system = system_directory()?;
    if directory.starts_with(&system) || output.starts_with(&system) {
        return Err("learning replay cannot use the system learning directory".into());
    }
    if directory == output {
        return Err("state directory and report must have distinct paths".into());
    }
    for (path, name) in [(&directory, "state directory"), (&output, "report")] {
        match fs::symlink_metadata(path) {
            Ok(_) => return Err(format!("{}: {name} already exists", path.display()).into()),
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    DirBuilder::new().mode(0o700).create(&directory)?;
    let mut writer = LearningWriter::start(&directory, true, |error| eprintln!("{error}"))?;
    let mut rows = Vec::with_capacity(cases.len());
    for case in &cases {
        let (mut session, before) = query(case, decoder, &writer, &mut model)?;
        let choices = case.choices();
        let mut selections = Vec::with_capacity(choices.len());
        for (step, selection) in choices.iter().enumerate() {
            let index = session
                .candidates()
                .iter()
                .position(|candidate| {
                    candidate.text == selection.text && candidate.consumed == selection.consumed
                })
                .ok_or_else(|| {
                    if case.selects.is_some() {
                        format!(
                            "{}: selection step {}: selected candidate not recalled",
                            case.id,
                            step + 1
                        )
                    } else {
                        format!("{}: selected candidate not recalled", case.id)
                    }
                })?;
            let committed = session.select(index).ok_or_else(|| {
                format!(
                    "{}: selection step {}: learning writer stopped before selection",
                    case.id,
                    step + 1
                )
            })?;
            selections.push(Commit {
                consumed: selection.consumed,
                remaining_input: session.input().to_owned(),
                text: committed,
            });
            if step + 1 < choices.len() {
                refine(&mut session, decoder, &mut model, |_| ())?;
                session.browse();
            }
        }
        let selection = if case.select.is_some() {
            selections.pop()
        } else {
            None
        };
        let (_, after) = query(case, decoder, &writer, &mut model)?;
        rows.push(Row {
            after,
            before,
            context: &case.context,
            id: &case.id,
            input: &case.input,
            selection,
            selections,
        });
    }
    let mut seen = BTreeSet::new();
    let queries: Vec<_> = cases
        .iter()
        .filter(|case| seen.insert((&case.input, &case.context)))
        .collect();
    let mut query_all = |writer: &LearningWriter| -> super::Result<Vec<Query>> {
        queries
            .iter()
            .map(|case| {
                let (_, result) = query(case, decoder, writer, &mut model)?;
                Ok(Query {
                    context: &case.context,
                    input: &case.input,
                    result,
                })
            })
            .collect()
    };
    let read_snapshot = || match fs::read(directory.join("learning.json")) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    };
    let before_reload = query_all(&writer)?;
    writer.finish()?;
    let saved = read_snapshot()?;
    let mut writer = LearningWriter::start(&directory, true, |error| eprintln!("{error}"))?;
    let reloaded = query_all(&writer)?;
    writer.finish()?;
    let reload_preserved_snapshot = read_snapshot()? == saved;
    let reload_preserved_rankings = before_reload == reloaded;
    write_report(
        &output,
        &Report {
            before_reload,
            format: "yanliu-learning-replay-v1",
            reload_preserved_rankings,
            reload_preserved_snapshot,
            reloaded,
            rows,
            state_dir: &directory,
        },
    )?;
    writeln!(
        io::stdout().lock(),
        "{}",
        json!({
            "cases": cases.len(),
            "queries_after_reload": queries.len(),
            "reload_preserved_snapshot": reload_preserved_snapshot,
            "reload_preserved_rankings": reload_preserved_rankings,
        })
    )?;
    Ok(())
}
