#!/usr/bin/env python3
"""Mix desktop manuals, private assistant prose and reviewed synthetic cases for local training."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import random
import struct
import tempfile

import prepare_general_corpus as corpus

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261213
SESSION_CHARS = 12_000
# Keep repetitive sources from crowding out the smaller technical manuals.
LIMITS = {"local-codex": 1_000_000, "libreoffice-help": 150_000,
          "lccc": 2_500_000, "naturalconv": 1_500_000, "cped": 800_000,
          "synthetic-software": 1_500_000, "synthetic-daily": 550_000,
          "synthetic-office": 350_000, "synthetic-science": 250_000}
BOOKS = {"man": 500_000, "commands": 200_000, "oi": 250_000, "docker": 150_000,
         "kubernetes": 250_000, "progit": 300_000, "vue": 200_000, "xlsum": 600_000}
DEV_SOURCE = "debian-reference"


def read_documents(folder, manifest, inputs):
    metadata = folder / manifest
    path = folder / "documents.jsonl"
    inputs[str(metadata)] = corpus.digest(metadata)
    inputs[str(path)] = corpus.digest(path)
    record = json.loads(metadata.read_text())
    rehearsal = manifest == "recipe.json"
    expected = record["outputs"][path.name] if rehearsal else record["documents_sha256"]
    if inputs[str(path)] != expected:
        raise ValueError(f"document hash mismatch: {path}")
    with path.open() as stream:
        for row in map(json.loads, stream):
            if rehearsal and (row["split"] != "train" or row["source"] not in {"lccc", "naturalconv", "cped"}):
                continue
            yield row["source"], row["group"], row["text"]


def manuals(folder, inputs):
    """Read only the named line ranges of the previously downloaded public collections."""
    manifest = folder / "sources.json"
    metadata = json.loads(manifest.read_text())
    path = folder / "train.txt"
    inputs[str(manifest)] = corpus.digest(manifest)
    inputs[str(path)] = corpus.digest(path)
    if inputs[str(path)] != metadata["sha256"]:
        raise ValueError(f"text hash mismatch: {path}")
    with path.open() as stream:
        offset = 0
        for source, entry in sorted(metadata["sources"].items(), key=lambda pair: pair[1]["first_line"]):
            if source not in BOOKS:
                continue
            start = entry["first_line"] - 1
            end = start + entry["paragraphs"]
            for line in islice(stream, start - offset, end - offset):
                yield source, "", line.strip()
            offset = end


def synthetic(folder, inputs):
    checksum = hashlib.sha256()
    files = sorted(folder.glob("synthetic-*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No synthetic training files under {folder}")
    for path in files:
        data = path.read_bytes()
        checksum.update(path.name.encode() + b"\0" + hashlib.sha256(data).digest())
        for row in map(json.loads, data.splitlines()):
            yield "synthetic-" + row["bucket"], "", row["context"] + row["gold"]
    inputs["synthetic"] = {"files": len(files), "sha256": checksum.hexdigest(),
                           "rule": "sorted UTF-8 filename + NUL + raw SHA-256 of file",
                           "source": "data/training/synthetic-*.jsonl; reviewed agent generations, local use"}


def mix(sources, excluded, output):
    counts = defaultdict(Counter)
    sessions = Counter()
    seen = corpus.open_dedup(":memory:")
    # Reserve even a short context suffix from a longer benchmark sentence.
    blocked = defaultdict(set)
    for value in excluded:
        suffix = value[-6:]
        blocked[len(suffix)].add(suffix)
    with (output / "train.txt").open("x") as train, (output / "dev.txt").open("x") as dev:
        for source in sorted(sources, key=lambda name: (name != DEV_SOURCE, name)):
            rows = sources.pop(source)
            random.Random(f"{SEED}:{source}").shuffle(rows)
            stats = counts[source]
            stats["available"] = len(rows)
            limit = LIMITS.get(source, BOOKS.get(source))
            for group, text in rows:
                if limit and stats["characters"] + len(text) > limit:
                    break
                session = source, group
                if source.startswith("local-") and sessions[session] + len(text) > SESSION_CHARS:
                    stats["session_cap"] += 1
                    continue
                normalized = corpus.canonical(text)
                if any(normalized[i:i + width] in fragments
                       for width, fragments in blocked.items()
                       for i in range(len(normalized) - width + 1)):
                    stats["evaluation_fragment"] += 1
                    continue
                keys = corpus.near_keys(normalized)
                duplicate = corpus.duplicate_reason(seen, normalized, keys)
                if duplicate:
                    stats[duplicate] += 1
                    continue
                corpus.remember_text(seen, normalized, keys)
                print(text, file=dev if source == DEV_SOURCE else train)
                sessions[session] += len(text)
                stats["paragraphs"] += 1
                stats["characters"] += len(text)
    seen.close()
    for source in (DEV_SOURCE, "gnome-help", "local-claude", "local-codex", "local-grok", "synthetic-software"):
        if not counts[source]["characters"]:
            raise ValueError(f"No usable text for {source}")
    return counts


def prepare(args, output):
    inputs = {}
    sources = defaultdict(list)
    datasets = [(args.cache / "agents", "summary.json"), (args.cache / "desktop", "sources.json")]
    if args.rehearsal:
        datasets.append((args.rehearsal, "recipe.json"))
    for folder, manifest in datasets:
        for source, group, text in read_documents(folder, manifest, inputs):
            sources[source].append((group, text))
    for folder in args.manuals:
        for source, group, text in manuals(folder, inputs):
            sources[source].append((group, text))
    for source, group, text in synthetic(ROOT / "data/training", inputs):
        sources[source].append((group, text))
    panels = sorted((ROOT / "data/eval").glob("*.jsonl")) + args.exclude
    excluded, panels = corpus.evaluation_exclusions(panels, minimum=4)
    counts = mix(sources, excluded, output)
    recipe = {"private": True, "seed": SEED, "inputs": inputs, "sources": counts,
              "session_cap": SESSION_CHARS, "limits": LIMITS | BOOKS, "dev_source": DEV_SOURCE,
              "excluded": panels, "exclusion": "last 4-6 normalized context+gold characters, matched anywhere",
              "scripts": {p.name: corpus.digest(p) for p in (Path(__file__), Path(corpus.__file__))},
              "outputs": {p.name: corpus.digest(p) for p in output.glob("*.txt")}}
    corpus.write_json(output / "recipe.json", recipe)
    with args.model.open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        metadata = json.loads(stream.read(length))["__metadata__"]
    provenance = {"license": "Mixed source terms; local research use only, no redistribution",
                  "data_classification": "private: includes local Claude, Codex and Grok assistant prose",
                  "attribution": "GNOME, Linux, public manuals, private assistant replies and synthetic training cases; see input manifests",
                  "parent_sha256": corpus.digest(args.model), "parent_provenance": json.loads(metadata["provenance"]),
                  "corpus_recipe_sha256": corpus.digest(output / "recipe.json")}
    corpus.write_json(output / "spec.json", {"config": json.loads(metadata["config"]),
                                           "vocab": json.loads(metadata["vocab"]), "provenance": provenance})
    print(json.dumps({key: stat["characters"] for key, stat in counts.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="parent of agents/ and desktop/")
    parser.add_argument("--rehearsal", type=Path, help="previous mixed corpus; replay only training dialogue")
    parser.add_argument("--manuals", type=Path, nargs="+", default=[], help="public train.txt + sources.json directories")
    parser.add_argument("--exclude", type=Path, nargs="+", default=[], help="additional evaluation JSONL files")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        prepare(args, Path(temp))
        Path(temp).rename(args.output)


if __name__ == "__main__":
    main()
