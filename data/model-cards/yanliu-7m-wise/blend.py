"""Blend the two retained FP32 checkpoints, then quantize with the trainer's per-row scale."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

parent, tuned, alpha, out = sys.argv[1:]
alpha = float(alpha)
torch.set_num_threads(1)
with safe_open(parent, framework="pt") as p, safe_open(tuned, framework="pt") as t:
    metadata = t.metadata()
    assert p.metadata()["vocab"] == metadata["vocab"] and p.metadata()["config"] == metadata["config"]
    assert p.keys() == t.keys() and p.metadata()["precision"] == metadata["precision"] == "f32"
    tensors = {}
    for name in p.keys():
        value = torch.lerp(p.get_tensor(name), t.get_tensor(name), alpha)
        if value.ndim == 2 and name != "pos.weight":
            scale = value.abs().amax(dim=1).clamp(min=1e-8) / 127
            tensors[name] = (value / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
            tensors[name + ".scale"] = scale
        else:
            tensors[name] = value
metadata.update(precision="int8", blend_alpha=str(alpha),
                blend_base_sha256=hashlib.sha256(Path(parent).read_bytes()).hexdigest(),
                blend_tuned_sha256=hashlib.sha256(Path(tuned).read_bytes()).hexdigest())
data = save(tensors, metadata)
end = 8 + int.from_bytes(data[:8], "little")
# Canonical header makes independently rebuilt private files byte-identical.
header = json.dumps(json.loads(data[8:end]), ensure_ascii=False, sort_keys=True,
                    separators=(",", ":")).encode()
header += b" " * (-len(header) % 8)
with open(out, "xb") as f:
    f.write(len(header).to_bytes(8, "little") + header + data[end:])
