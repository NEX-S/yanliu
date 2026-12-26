use clap::Parser;
use serde::{Deserialize, Deserializer};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const DEVICES: [&str; 3] = ["cpu", "gpu", "npu"];

#[derive(Parser)]
#[command(name = "yanliu-ibus", about = "Offline GNOME Chinese input service")]
pub struct Args {
    // IBus component command lines pass --ibus; it selects nothing.
    #[arg(long)]
    pub ibus: bool,
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub ibus_address: Option<String>,
    #[arg(long, requires = "ibus_address")]
    pub register: bool,
    #[arg(long)]
    pub data_dir: Option<PathBuf>,
    #[arg(long)]
    pub model: Option<PathBuf>,
    #[arg(long, value_parser = DEVICES)]
    pub device: Option<String>,
    #[arg(long)]
    pub runtime_dir: Option<PathBuf>,
    #[arg(long)]
    pub user_dictionary: Option<PathBuf>,
    #[arg(long)]
    pub contextual_learning: bool,
    #[arg(long)]
    pub no_learning: bool,
}

// A missing optional field is allowed; explicit null is a type error.
fn supplied<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    de: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(de).map(Some)
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default, deserialize_with = "supplied")]
    data_dir: Option<PathBuf>,
    #[serde(default, deserialize_with = "supplied")]
    learning_enabled: Option<bool>,
    #[serde(default, deserialize_with = "supplied")]
    model: Option<PathBuf>,
    #[serde(default, deserialize_with = "supplied")]
    device: Option<String>,
    #[serde(default, deserialize_with = "supplied")]
    runtime_dir: Option<PathBuf>,
    #[serde(default, deserialize_with = "supplied")]
    user_dictionary: Option<PathBuf>,
    #[serde(default, deserialize_with = "supplied")]
    contextual_learning: Option<bool>,
}

/// Paths in the file are relative to its directory.
fn read_config(path: &Path) -> Result<FileConfig> {
    let bytes = std::fs::read(path)?;
    // Structs also deserialize from JSON arrays, field by field.
    if bytes.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{') {
        return Err("config must be an object".into());
    }
    let file: FileConfig = serde_json::from_slice(&bytes)?;
    if file
        .device
        .as_deref()
        .is_some_and(|d| !DEVICES.contains(&d))
    {
        return Err("device must be cpu, gpu or npu".into());
    }
    let base = path.parent().expect("a readable file has a parent");
    Ok(FileConfig {
        data_dir: file.data_dir.map(|p| base.join(p)),
        model: file.model.map(|p| base.join(p)),
        runtime_dir: file.runtime_dir.map(|p| base.join(p)),
        user_dictionary: file.user_dictionary.map(|p| base.join(p)),
        ..file
    })
}

#[derive(Debug)]
pub struct Settings {
    pub data_dir: PathBuf,
    pub model: PathBuf,
    pub device: String,
    /// Present exactly when `device` is an accelerator.
    pub runtime_dir: Option<PathBuf>,
    pub user_dictionary: Option<PathBuf>,
    pub learning_enabled: bool,
    pub contextual_learning: bool,
}
impl Settings {
    /// Defaults, then the config file, then explicit command-line values.
    pub fn resolve(args: &Args) -> Result<Self> {
        let file = match &args.config {
            Some(path) => {
                read_config(path).map_err(|cause| format!("{}: {cause}", path.display()))?
            }
            None => FileConfig::default(),
        };
        let data_dir = args
            .data_dir
            .clone()
            .or(file.data_dir)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data"));
        let device = args
            .device
            .clone()
            .or(file.device)
            .unwrap_or_else(|| "cpu".into());
        let runtime_dir = args.runtime_dir.clone().or(file.runtime_dir);
        if (device == "cpu") == runtime_dir.is_some() {
            return Err("runtime_dir is required for gpu/npu and must be absent for cpu".into());
        }
        let learning_enabled = !args.no_learning && file.learning_enabled.unwrap_or(true);
        Ok(Self {
            model: args
                .model
                .clone()
                .or(file.model)
                .unwrap_or_else(|| data_dir.join("models/sentence-model.safetensors")),
            data_dir,
            device,
            runtime_dir,
            user_dictionary: args.user_dictionary.clone().or(file.user_dictionary),
            learning_enabled,
            contextual_learning: learning_enabled
                && (args.contextual_learning || file.contextual_learning.unwrap_or(false)),
        })
    }
}

#[cfg(test)]
mod tests;
