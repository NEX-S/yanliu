//! Candidate checks for JSONL cases; every case stays in the denominator.
use super::{CandidateReport, Scoring, print_json, refine, type_input, write_report};
use serde::{Deserialize, Deserializer, Serialize};
use std::{
    collections::BTreeMap,
    fmt::Display,
    fs::File,
    io::{self, BufRead, BufReader},
    path::Path,
    sync::{Arc, Mutex},
    thread,
};
use yanliu::{Candidate, Decoder, Session, model::Model};

#[derive(Deserialize)]
struct Case {
    #[serde(default)]
    id: String,
    input: String,
    #[serde(default)]
    context: String,
    #[serde(rename = "gold", alias = "golds", deserialize_with = "targets")]
    golds: Vec<String>,
    #[serde(default)]
    bucket: String,
}

fn targets<'de, D: Deserializer<'de>>(de: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Targets {
        One(String),
        Many(Vec<String>),
    }
    Ok(match Targets::deserialize(de)? {
        Targets::One(text) => vec![text],
        Targets::Many(texts) => texts,
    })
}

#[derive(Default, Serialize)]
struct Metrics {
    breakages: usize,
    n: usize,
    recall: usize,
    rescues: usize,
    static_top1: usize,
    static_top5: usize,
    top1: usize,
    top5: usize,
}

impl Metrics {
    fn add(&mut self, static_rank: Option<usize>, rank: Option<usize>) {
        self.n += 1;
        self.top1 += usize::from(rank == Some(1));
        self.top5 += usize::from(rank.is_some_and(|rank| rank <= 5));
        self.recall += usize::from(rank.is_some());
        self.static_top1 += usize::from(static_rank == Some(1));
        self.static_top5 += usize::from(static_rank.is_some_and(|rank| rank <= 5));
        self.rescues += usize::from(static_rank != Some(1) && rank == Some(1));
        self.breakages += usize::from(static_rank == Some(1) && rank != Some(1));
    }
}

/// One-based rank of a target converting the whole input; a Completion includes untyped text.
fn rank(session: &Session, golds: &[String]) -> Option<usize> {
    session
        .candidates()
        .iter()
        .position(|candidate| {
            candidate.converts(session.input()) && golds.contains(&candidate.text)
        })
        .map(|index| index + 1)
}

#[derive(Serialize)]
struct Row {
    candidates: Vec<CandidateReport>,
    id: String,
    rank: Option<usize>,
    scoring: Option<Scoring<CandidateReport>>,
    static_rank: Option<usize>,
}

#[derive(Serialize)]
struct Report {
    buckets: BTreeMap<String, Metrics>,
    format: &'static str,
    rows: Vec<Row>,
}

fn menu(candidates: &[Candidate]) -> Vec<CandidateReport> {
    candidates.iter().map(CandidateReport::from).collect()
}

fn check(
    data: &Path,
    line: usize,
    text: io::Result<String>,
    decoder: &Arc<Decoder>,
    model: Option<&mut Model>,
) -> super::Result<(String, Row)> {
    let at = |error: &dyn Display| format!("{}:{}: {error}", data.display(), line + 1);
    let case: Case = serde_json::from_str(&text.map_err(|e| at(&e))?).map_err(|e| at(&e))?;
    if case.input.is_empty() || case.golds.is_empty() || case.golds.iter().any(String::is_empty) {
        return Err(at(&"input and every gold must be nonempty").into());
    }
    let mut session = Session::new(decoder.clone(), None);
    type_input(&mut session, &case.context, &case.input).map_err(|error| at(&error))?;
    let static_rank = rank(&session, &case.golds);
    let (rank, scoring) = if let Some(model) = model {
        let (candidates, promotion) = refine(&mut session, decoder, model, menu)?;
        (
            rank(&session, &case.golds),
            Some(Scoring {
                candidates,
                promotion,
            }),
        )
    } else {
        (static_rank, None)
    };
    let id = if case.id.is_empty() {
        (line + 1).to_string()
    } else {
        case.id
    };
    Ok((
        case.bucket,
        Row {
            candidates: menu(session.candidates()),
            id,
            rank,
            scoring,
            static_rank,
        },
    ))
}

pub fn run(
    data: &Path,
    output: &Path,
    decoder: &Arc<Decoder>,
    model: Option<Model>,
) -> super::Result<()> {
    let mut parallel = false;
    let reader: Box<dyn BufRead + Send> = if data == Path::new("-") {
        Box::new(BufReader::new(io::stdin()))
    } else {
        let file = File::open(data).map_err(|error| format!("{}: {error}", data.display()))?;
        parallel = file.metadata()?.is_file();
        Box::new(BufReader::new(file))
    };

    // No work queue: one line per worker, and no more reads after an error.
    let lines = Mutex::new(Some(reader.lines().enumerate()));
    let evaluate = |mut model: Option<Model>| {
        let mut checked = Vec::new();
        loop {
            let next = lines.lock().unwrap().as_mut().and_then(Iterator::next);
            let Some((line, text)) = next else { break };
            let result = check(data, line, text, decoder, model.as_mut());
            // Independent cases share CPU weights, not a composition's prefix cache.
            if let Some(next) = model.as_ref().and_then(Model::cpu_worker) {
                model = Some(next);
            }
            if result.is_err() {
                *lines.lock().unwrap() = None;
            }
            checked.push((line, result));
        }
        checked
    };
    let mut checked = thread::scope(|scope| -> super::Result<_> {
        let mut workers = Vec::new();
        if parallel && let Some(source) = &model {
            for _ in 1..thread::available_parallelism()?.get().min(4) {
                let Some(worker) = source.cpu_worker() else {
                    break;
                };
                workers.push(
                    thread::Builder::new().spawn_scoped(scope, move || evaluate(Some(worker)))?,
                );
            }
        }
        let mut results = evaluate(model);
        for worker in workers {
            results.extend(worker.join().unwrap());
        }
        Ok(results)
    })?;

    // Report both successes and the first failure in input order.
    checked.sort_unstable_by_key(|(line, _)| *line);
    let mut buckets: BTreeMap<String, Metrics> = BTreeMap::new();
    let mut all = Metrics::default();
    let mut rows = Vec::with_capacity(checked.len());
    for (_, result) in checked {
        let (bucket, row) = result?;
        all.add(row.static_rank, row.rank);
        if !bucket.is_empty() && bucket != "all" {
            buckets
                .entry(bucket)
                .or_default()
                .add(row.static_rank, row.rank);
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Err(format!("{}: no cases", data.display()).into());
    }
    buckets.insert("all".into(), all);
    let report = Report {
        buckets,
        format: "yanliu-candidate-check-v1",
        rows,
    };
    if output == Path::new("-") {
        print_json(&report)
    } else {
        write_report(output, &report)?;
        print_json(&report.buckets)
    }
}
