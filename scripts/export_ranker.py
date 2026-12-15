#!/usr/bin/env python3
"""Export the source context64 character scorer as a fixed shared-prefix OpenVINO IR.

Install scripts/accelerator-requirements.txt in a private virtual environment.
The new output directory binds the source weights, config, vocabulary and license
to both IR files; the source artifact is never modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import openvino as ov
import torch
from openvino import opset13 as op
from safetensors.torch import load_file
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/chinese-ime-training/neural"))
from initialize import load_initial_model


WIDTH = 96
ROWS = 32


class Scorer(torch.nn.Module):
    """Each token attends to itself and its ancestors, never to a sibling prefix."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, positions, mask, rows):
        x = self.model.tok(tokens) + self.model.pos(positions)
        for block in self.model.blocks:
            heads = block.n_head
            qkv = block.qkv(block.ln1(x)).chunk(3, dim=-1)
            shape = (1, WIDTH, heads, self.model.cfg.n_embd // heads)
            q, k, v = (part.reshape(shape).transpose(1, 2) for part in qkv)
            attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + block.proj(attention.transpose(1, 2).reshape_as(x))
            x = x + block.out(F.gelu(block.fc(block.ln2(x))))

        hidden = self.model.ln_f(torch.index_select(x, 0, rows))
        logits = self.model.head(hidden)
        # Local maxima prevent small FP16 exponentials in a full-vocab reduction.
        grouped = F.pad(logits, (0, (-logits.shape[-1]) % 256), value=-float("inf"))
        return logits - grouped.reshape(ROWS, -1, 256).logsumexp(-1).logsumexp(-1, keepdim=True)


def preserve_int8(ir, source):
    # The strict PyTorch loader expands quantized weights. Use original bytes
    # and row scales in the IR so the compiler can keep compressed matrices.
    tensors = load_file(source)
    matrices = {k for k, value in tensors.items() if value.dtype == torch.int8}
    for node in ir.get_ops():
        name = node.get_friendly_name().removeprefix("self.model.")
        if node.get_type_name() != "Constant" or name not in matrices:
            continue
        values = tensors[name]
        scale = tensors[name + ".scale"][:, None]
        if not torch.equal(torch.from_numpy(node.get_data().copy()), values.float() * scale):
            raise ValueError(f"IR weight mismatch for {name}")
        restored = op.multiply(op.convert(op.constant(values.numpy()), ov.Type.f32), op.constant(scale.numpy()))
        node.output(0).replace(restored.output(0))
        matrices.remove(name)
    if matrices:
        raise ValueError(f"unmatched quantized matrices: {sorted(matrices)}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory; existing destinations are rejected")
    args = parser.parse_args()
    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise FileExistsError(f"output directory already exists: {args.output_dir}")
    source_sha = digest(args.source)
    torch.set_num_threads(4)
    model, cfg, vocab, metadata = load_initial_model(args.source)
    if cfg.context != 64:
        raise ValueError("the accelerator scorer requires source context64")
    scorer = Scorer(model.eval()).eval()
    inputs = (torch.full((WIDTH,), 2, dtype=torch.int32), torch.arange(WIDTH, dtype=torch.int32) % cfg.context,
              torch.triu(torch.full((WIDTH, WIDTH), -10000.), diagonal=1), torch.arange(ROWS, dtype=torch.int32))
    with torch.no_grad():
        ir = ov.convert_model(scorer, example_input=inputs)
    for port, name in zip(ir.inputs, ["tokens", "positions", "mask", "rows"], strict=True):
        port.get_tensor().set_names({name})
    ir.output(0).get_tensor().set_names({"logp"})
    ir.reshape({port: tensor.shape for port, tensor in zip(ir.inputs, inputs, strict=True)})
    preserve_int8(ir, args.source)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{args.output_dir.name}-", dir=args.output_dir.parent) as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        xml = staging / args.source.with_suffix(".xml").name
        ov.serialize(ir, xml)
        if digest(args.source) != source_sha:
            raise ValueError("source artifact changed during export")
        manifest = {
            "format": "yanliu-tree-ir-v2", "width": WIDTH, "rows": ROWS,
            "source_sha256": source_sha, "xml_sha256": digest(xml),
            "bin_sha256": digest(xml.with_suffix(".bin")),
            "config": json.loads(metadata["config"]), "vocab": vocab,
            "license": metadata["license"], "attribution": metadata["attribution"],
            "openvino_version": ov.__version__,
        }
        xml.with_suffix(".openvino.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise FileExistsError(f"output directory already exists: {args.output_dir}")
        staging.rename(args.output_dir)
    print(json.dumps({key: value for key, value in manifest.items() if key != "vocab"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
