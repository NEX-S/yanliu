use super::Result;
use ::openvino::{Core, DeviceType, ElementType, InferRequest, RwPropertyKey, Shape, Tensor};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::Read,
    path::{Path, PathBuf},
    sync::Mutex,
};

mod tree;

pub(super) const CONTEXT: usize = 64;

/// The IR prepared from one exact source model.
#[derive(Deserialize)]
struct Metadata {
    format: String,
    source_sha256: String,
    xml_sha256: String,
    bin_sha256: String,
}

type Index = HashMap<char, i32>;

// Shared by search and reranking. 224 rows occupy ~8 MiB at 9,506 tokens.
const CACHE_ROWS: usize = 7 * tree::ROWS;

pub(super) struct Ranker {
    request: InferRequest,
    index: Index,
    tokens: Tensor,
    positions: Tensor,
    mask: Tensor,
    rows: Tensor,
    output: Tensor,
    vocab: usize,
    context: Vec<i32>,
    cache: HashMap<String, usize>,
    scores: Vec<f32>,
    free: Vec<usize>,
}

fn checked_bytes(path: &Path, expected: &str) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if format!("{:x}", Sha256::digest(&bytes)) != expected {
        return Err(format!("{}: SHA-256 does not match ranker metadata", path.display()).into());
    }
    Ok(bytes)
}

fn vocabulary(path: &Path, expected: &str) -> Result<Vec<String>> {
    let mut file = std::fs::File::open(path)?;
    let mut length = [0; 8];
    file.read_exact(&mut length)?;
    let size = u64::from_le_bytes(length);
    if size > file.metadata()?.len().saturating_sub(8) {
        return Err("truncated safetensors header".into());
    }
    let mut header = vec![0; usize::try_from(size)?];
    file.read_exact(&mut header)?;
    // The accelerator needs only the vocabulary, but must authenticate every source byte.
    let mut hash = Sha256::new();
    hash.update(length);
    hash.update(&header);
    std::io::copy(&mut file, &mut hash)?;
    if format!("{:x}", hash.finalize()) != expected {
        return Err("SHA-256 does not match ranker metadata".into());
    }
    let metadata: Value = serde_json::from_slice(&header)?;
    Ok(serde_json::from_str(
        metadata["__metadata__"]["vocab"]
            .as_str()
            .ok_or("source model has no vocabulary")?,
    )?)
}

impl Ranker {
    pub(super) fn load(source: &Path, runtime_dir: &Path, device: &str) -> Result<Self> {
        let device = match device {
            "gpu" => DeviceType::GPU,
            "npu" => DeviceType::NPU,
            _ => return Err("accelerator device must be gpu or npu".into()),
        };
        // Verify the selected source and its fixed IR before loading the device.
        let path = source.with_extension("openvino.json");
        let bytes = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let info: Metadata = serde_json::from_slice(&bytes)?;
        if info.format != "yanliu-tree-ir-v2" {
            return Err(format!(
                "{}: expected yanliu-tree-ir-v2, got {:?}",
                path.display(),
                info.format
            )
            .into());
        }
        let (index, vocab_size) = {
            let vocab = vocabulary(source, &info.source_sha256)
                .map_err(|e| format!("{}: {e}", source.display()))?;
            // Reserved tokens such as `<pad>` never match a character, as on CPU.
            let index = vocab
                .iter()
                .enumerate()
                .filter_map(|(token, text)| text.parse::<char>().ok().map(|ch| (ch, token as i32)))
                .collect();
            (index, vocab.len())
        };
        let xml = checked_bytes(&source.with_extension("xml"), &info.xml_sha256)?;
        let library = runtime_dir.join("libopenvino_c.so");
        let library = library
            .canonicalize()
            .map_err(|error| format!("{}: {error}", library.display()))?;
        // The official bindings load one runtime for the process; reject a different explicit path.
        static LOADED: Mutex<Option<(PathBuf, Vec<libloading::Library>)>> = Mutex::new(None);
        let mut loaded = LOADED.lock().expect("OpenVINO loader lock poisoned");
        if loaded.as_ref().is_some_and(|(path, _)| path != &library) {
            return Err("a different OpenVINO runtime is already loaded in this process".into());
        }
        if loaded.is_none() {
            let runtime_dir = library
                .parent()
                .expect("canonical library path has a parent");
            let mut dependencies = Vec::new();
            for name in ["libtbb.so.12", "libopenvino.so.2600"] {
                // Official archive libraries have no RUNPATH; preload their explicit siblings.
                dependencies.push(unsafe { libloading::Library::new(runtime_dir.join(name))? });
            }
            openvino_sys::library::load_from(library.clone()).map_err(std::io::Error::other)?;
            *loaded = Some((library, dependencies));
        }
        drop(loaded);
        let path = source.with_extension("bin");
        let weights = (|| -> Result<_> {
            let mut file = std::fs::File::open(&path)?;
            let length = file.metadata()?.len().try_into()?;
            let mut weights = Tensor::new(ElementType::U8, &Shape::new(&[length])?)?;
            let bytes = weights.get_data_mut::<u8>()?;
            file.read_exact(bytes)?;
            if file.read(&mut [0])? != 0 {
                return Err("ranker weights changed length during reading".into());
            }
            if format!("{:x}", Sha256::digest(bytes)) != info.bin_sha256 {
                return Err("SHA-256 does not match ranker metadata".into());
            }
            Ok(weights)
        })()
        .map_err(|error| format!("{}: {error}", path.display()))?;
        let mut core = Core::new()?;
        core.set_property(&device, &RwPropertyKey::HintPerformanceMode, "LATENCY")?;
        if device == DeviceType::GPU {
            core.set_property(&device, &RwPropertyKey::HintInferencePrecision, "f32")?;
        }
        let model = core.read_model_from_buffer(&xml, Some(&weights))?;
        drop(xml);
        let inputs = tree::INPUTS;
        if model.get_inputs_len()? != inputs.len() || model.get_outputs_len()? != 1 {
            return Err("ranker IR has unexpected port count".into());
        }
        for (i, &(name, ty, shape)) in inputs.iter().enumerate() {
            let port = model.get_input_by_index(i)?;
            if port.get_name()? != name
                || port.get_element_type()? != ty
                || port.get_shape()?.get_dimensions() != shape
            {
                return Err(format!("ranker IR input {i} must be {name} {ty:?} {shape:?}").into());
            }
        }
        let mut compiled = core.compile_model(&model, device)?;
        let output = compiled.get_output()?;
        let expected = [tree::ROWS as i64, vocab_size as i64];
        if output.get_element_type()? != ElementType::F32
            || output.get_shape()?.get_dimensions() != expected
        {
            return Err(format!("ranker IR output must be f32{expected:?}").into());
        }
        let request = compiled.create_infer_request()?;
        Ok(Self {
            tokens: request.get_tensor("tokens")?,
            positions: request.get_tensor("positions")?,
            mask: request.get_tensor("mask")?,
            rows: request.get_tensor("rows")?,
            output: request.get_output_tensor()?,
            request,
            index,
            vocab: vocab_size,
            context: Vec::new(),
            cache: HashMap::new(),
            scores: vec![0.; CACHE_ROWS * vocab_size],
            free: Vec::with_capacity(CACHE_ROWS),
        })
    }

    pub(super) fn contains_character(&self, character: char) -> bool {
        self.index.contains_key(&character)
    }
}

#[cfg(test)]
mod tests;
