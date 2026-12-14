use clap::{Parser, Subcommand};
use serde::{Serialize, Serializer};
use std::{
    error::Error,
    fs::{self, OpenOptions},
    io::{self, BufWriter, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::Arc,
};
use yanliu::{
    Candidate, Decoder, Dictionary, Session,
    model::{Model, Promotion},
};
#[path = "yanliu/evaluate.rs"]
mod evaluate;
#[path = "yanliu/learning_replay.rs"]
mod learning_replay;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Parser)]
#[command(about = "砚流: offline pinyin and learning diagnostics")]
struct Args {
    #[arg(long, default_value = "data/dictionaries")]
    dictionary_dir: PathBuf,
    /// Explicit user-managed Rime subset, read once at startup.
    #[arg(long)]
    user_dictionary: Option<PathBuf>,
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long, default_value = "cpu", value_parser = ["cpu", "gpu", "npu"])]
    device: String,
    #[arg(long)]
    runtime_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Decode pinyin with the dictionary and optional local language model.
    Decode {
        input: String,
        #[arg(long, default_value = "")]
        context: String,
    },
    /// Check JSONL cases through the same incremental Session used by IBus.
    Evaluate {
        /// JSONL file, or - for stdin. Fields: id, input, context, gold (or golds), bucket.
        #[arg(long)]
        data: PathBuf,
        /// New JSON report file, or - for stdout.
        #[arg(long, default_value = "-")]
        output: PathBuf,
    },
    /// Inspect or clear system selection preferences without loading assets.
    Learning {
        #[command(subcommand)]
        command: LearningCommand,
    },
}

#[derive(Subcommand)]
enum LearningCommand {
    List,
    Clear,
    /// Replay public explicit choices in a new isolated state, then reload it.
    Replay {
        #[arg(long)]
        data: PathBuf,
        /// Must not exist; never uses the system learning directory.
        #[arg(long)]
        state_dir: PathBuf,
        /// New JSON report file.
        #[arg(long)]
        output: PathBuf,
    },
}

// Batch diagnostics follow the same incremental key path as IBus.
fn type_input(session: &mut Session, context: &str, input: &str) -> Result<()> {
    session.set_context(context);
    for ch in input.chars() {
        session.insert(ch.encode_utf8(&mut [0; 4]))?;
    }
    Ok(())
}

fn refine<T>(
    session: &mut Session,
    decoder: &Decoder,
    model: &mut Model,
    before: impl FnOnce(&[Candidate]) -> T,
) -> Result<(T, Promotion)> {
    let mut snapshot = session.snapshot();
    let promotion = model
        .refine(&mut snapshot, decoder, || true)?
        .expect("synchronous CLI inference cannot be cancelled");
    let menu = before(&snapshot.candidates);
    session
        .apply_candidates(snapshot.revision, snapshot.candidates, &promotion)
        .expect("synchronous CLI revision cannot change");
    Ok((menu, promotion))
}

#[derive(Serialize, PartialEq)]
struct CandidateReport {
    consumed: usize,
    score_bits: u32,
    source: String,
    text: String,
}

impl From<&Candidate> for CandidateReport {
    fn from(candidate: &Candidate) -> Self {
        Self {
            consumed: candidate.consumed,
            score_bits: candidate.score.to_bits(),
            source: format!("{:?}", candidate.source),
            text: candidate.text.clone(),
        }
    }
}

#[derive(Serialize, PartialEq)]
struct Scoring<C> {
    candidates: Vec<C>,
    #[serde(serialize_with = "serialize_promotion")]
    promotion: Promotion,
}

// v1 reports expose f32 scores widened to JSON f64. Convert just this menu at write time.
fn serialize_promotion<S: Serializer>(
    promotion: &Promotion,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serde_json::to_value(promotion)
        .map_err(serde::ser::Error::custom)?
        .serialize(serializer)
}

fn write_report(path: &Path, report: &impl Serialize) -> Result<()> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let mut writer = BufWriter::new(file);
    if let Err(error) = serde_json::to_writer_pretty(&mut writer, report)
        .map_err(io::Error::from)
        .and_then(|()| writer.flush())
    {
        fs::remove_file(path).map_err(|cleanup| {
            format!(
                "{}: {error}; cannot remove incomplete report: {cleanup}",
                path.display()
            )
        })?;
        return Err(format!("{}: {error}", path.display()).into());
    }
    Ok(())
}

fn print_json(value: &impl Serialize) -> Result<()> {
    let mut writer = BufWriter::new(io::stdout().lock());
    serde_json::to_writer_pretty(&mut writer, value)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let assets = || -> Result<(Arc<Decoder>, Option<Model>)> {
        let decoder = Arc::new(Decoder::new(Dictionary::load_dir(
            &args.dictionary_dir,
            args.user_dictionary.as_deref(),
        )?));
        let model = match &args.model {
            Some(path) => Some(Model::load(
                path,
                &args.device,
                args.runtime_dir.as_deref(),
            )?),
            None if args.device != "cpu" || args.runtime_dir.is_some() => {
                return Err("--device gpu/npu and --runtime-dir require --model".into());
            }
            None => None,
        };
        Ok((decoder, model))
    };
    match args.command {
        Command::Decode { input, context } => {
            let (decoder, mut model) = assets()?;
            let mut session = Session::new(decoder.clone(), None);
            session.set_context(&context);
            session.insert(&input)?;
            if let Some(model) = &mut model {
                refine(&mut session, &decoder, model, |_| ())?;
            }
            session.browse();
            let mut output = BufWriter::new(io::stdout().lock());
            for (i, c) in session.candidates().iter().enumerate() {
                writeln!(
                    output,
                    "{}\t{}\tconsumed={}\t{:?}\t{:.4}",
                    i + 1,
                    c.text,
                    c.consumed,
                    c.source,
                    c.score
                )?;
            }
            output.flush()?;
        }
        Command::Evaluate { data, output } => {
            let (decoder, model) = assets()?;
            evaluate::run(&data, &output, &decoder, model)?;
        }
        Command::Learning {
            command:
                LearningCommand::Replay {
                    data,
                    state_dir,
                    output,
                },
        } => {
            let (decoder, model) = assets()?;
            let model = model.ok_or("learning replay requires --model")?;
            learning_replay::run(&data, &state_dir, &output, &decoder, model)?;
        }
        Command::Learning { command } => {
            let directory = yanliu::learning::state_directory()?;
            if let LearningCommand::Clear = command {
                yanliu::learning::clear(&directory)?;
            }
            print_json(&yanliu::learning::list(&directory)?)?;
        }
    }
    Ok(())
}
