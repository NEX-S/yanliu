#!/usr/bin/env python3
import argparse
from collections import Counter
from compression import zstd
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import unicodedata

ROOTS = {"claude": "projects", "codex": "sessions", "grok": "sessions"}

HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")
LINK = re.compile(r"!?\[([^\]]+)\]\([^)]*\)")
PRIVATE = re.compile(
    r"[/@{}<>\\]|www\.|(?:\d{1,3}\.){3}\d{1,3}|(?:[\da-f]{1,4}:){3}|\d{7,}|"
    r"1[3-9]\d[ -]?\d{4}[ -]?\d{4}|"
    r"api[_ -]?key|secret|password|passwd|authorization|bearer|token\s*[:=]|"
    r"密码|密钥|令牌|验证码|身份证|银行卡|手机号|家庭住址|[A-Za-z0-9_+=-]{32,}", re.I)
COMMAND = re.compile(
    r"^(?:\$\s*|(?:sudo|env|git|cargo|rustc|python[0-9.]*|pip[0-9.]*|node|npm|pnpm|"
    r"yarn|uv|bash|sh|zsh|cd|ls|cat|rg|grep|sed|awk|curl|wget|make|cmake|ctest|docker|"
    r"podman|kubectl|systemctl|journalctl|ssh|scp|rsync|chmod|chown|mkdir|rm|mv|cp)\s+[A-Za-z0-9_.-])")


def paragraphs(text):
    if re.search(r"<(?:think|analysis|reasoning|tool_call)", text, re.I):
        return
    fenced = False
    for line in unicodedata.normalize("NFKC", text).splitlines():
        if re.match(r"^\s*(?:```|~~~)", line):
            fenced = not fenced
            continue
        if fenced or line.startswith(("    ", "\t")) or line.lstrip().startswith(">") or line.count("|") >= 2:
            continue
        line = LINK.sub(r"\1", line)
        line = re.sub(r"`[^`]*`", "", line)
        line = re.sub(r"^\s*(?:#{1,6}\s*|[-*+]\s+|\d+[.、)]\s*)", "", line)
        line = line.replace("**", "").replace("__", "").strip()
        if PRIVATE.search(line):
            continue
        han = len(HAN.findall(line))
        if han < 12 or han / max(1, sum(c.isalnum() for c in line)) < 0.55:
            continue
        while len(line) > 384:
            cut = max(line.rfind(c, 160, 384) for c in "。！？；") + 1
            if cut < 160:
                cut = 384
            yield line[:cut]
            line = line[cut:].lstrip()
        if line:
            yield line


class Snapshot(io.RawIOBase):
    """Hash the same bytes we parse, even if a live session grows during import."""

    def __init__(self, raw, size):
        self.raw = raw
        self.remaining = size
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.remaining:
            return 0
        block = memoryview(buffer)[:self.remaining]
        n = self.raw.readinto(block)
        if not n:
            raise EOFError("source truncated while reading")
        self.digest.update(block[:n])
        self.remaining -= n
        return n


def session_source(path):
    if len(path.parts) < 3 or ".." in path.parts or "subagents" in path.parts:
        return None
    profile, folder = path.parts[:2]
    source = profile.partition("-")[0].removeprefix(".")
    name = path.name.removesuffix(".zst")
    if ROOTS.get(source) != folder or not name.endswith(".jsonl"):
        return None
    if source == "grok" and name != "chat_history.jsonl":
        return None
    return source


def drain(stream):
    while stream.read(1024 * 1024):
        pass


def sessions(archive, summary):
    if archive:
        with archive.open("rb") as raw:
            snapshot = Snapshot(raw, os.fstat(raw.fileno()).st_size)
            with zstd.open(snapshot, "rb") as stream, tarfile.open(fileobj=stream, mode="r|", stream=True) as tar:
                count = 0
                for member in tar:
                    if not member.isfile():
                        continue
                    path = Path(member.name)
                    source = session_source(path)
                    if source:
                        count += 1
                        with tar.extractfile(member) as file:
                            yield source, path, file, member.size, True
                # tar stops at its end marker, before the zstd frame checksum.
                drain(stream)
            if not count:
                raise ValueError("archive contains no recognized sessions")
            summary["archive_sha256"] = snapshot.digest.hexdigest()

    home = Path.home()
    for source, folder in ROOTS.items():
        root = home / ("." + source) / folder
        for path in sorted(root.rglob("*.jsonl*")):
            if session_source(path.relative_to(home)) and not path.is_symlink() and path.is_file():
                with path.open("rb") as file:
                    yield source, path, file, os.fstat(file.fileno()).st_size, False


def assistant_texts(source, stream, group, stats, live):
    for number, line in enumerate(stream, 1):
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            if live and not line.endswith(b"\n"):
                stats["incomplete_tail"] += 1
                return
            raise ValueError(f"invalid {source} record at line {number}") from error

        kind = record.get("type")
        if source == "claude":
            if kind != "assistant" or record.get("isSidechain") or record.get("isMeta"):
                continue
            message = record["message"]
            group = record.get("sessionId") or group
        elif source == "grok":
            if kind != "assistant":
                continue
            message = record
        else:
            if kind == "session_meta":
                meta = record["payload"]
                origin = meta.get("source")
                if isinstance(origin, dict) and "subagent" in origin:
                    # Child logs may replay a parent session_meta before their own reply.
                    stats["subagent_files_excluded"] += 1
                    drain(stream)
                    return
                group = meta["id"]
                continue
            if kind != "response_item" or record["payload"]["type"] != "message":
                continue
            message = record["payload"]

        role = message.get("role", kind if source == "grok" else None)
        if (role != "assistant"
                or message.get("channel") not in (None, "final", "commentary")
                or message.get("phase") not in (None, "final_answer", "commentary")
                or message.get("recipient") not in (None, "all")):
            continue
        content = message["content"]
        if source != "codex" and isinstance(content, str):
            yield group, content
        else:
            block_type = "output_text" if source == "codex" else "text"
            for item in content:
                if item["type"] == block_type:
                    yield group, item["text"]


def documents(source, bodies, counts, seen):
    for group, body in bodies:
        counts["assistant_blocks"] += 1
        for text in paragraphs(body):
            if COMMAND.search(text):
                counts["command_paragraphs_removed"] += 1
                continue
            key = hashlib.sha256(text.encode()).digest()
            if key in seen:
                counts["duplicate_paragraphs"] += 1
                continue
            seen.add(key)
            counts["paragraphs"] += 1
            counts["characters"] += len(text)
            yield {"source": "local-" + source, "group": hashlib.sha256(group.encode()).hexdigest(), "text": text}


def prepare(output, archive):
    stats = {source: Counter() for source in ROOTS}
    summary = {"private": True, "sources": stats}
    groups = {source: set() for source in ROOTS}
    seen = set()
    with (output / "documents.jsonl").open("w") as docs, (output / "sources.jsonl").open("w") as sources:
        for source, path, raw, size, archived in sessions(archive, summary):
            counts = stats[source]
            start = counts["paragraphs"]
            snapshot = Snapshot(raw, size)
            compressed = path.suffix == ".zst"
            name = path.parent.name if source == "grok" else path.name.removesuffix(".zst").removesuffix(".jsonl")
            with zstd.open(snapshot, "rb") if compressed else io.BufferedReader(snapshot) as stream:
                bodies = assistant_texts(source, stream, name, counts, live=not archived and not compressed)
                for row in documents(source, bodies, counts, seen):
                    groups[source].add(row["group"])
                    docs.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["files"] += 1
            counts["archive_files"] += int(archived)
            sources.write(json.dumps({"source": source, "archived": archived, "bytes": size,
                                      "sha256": snapshot.digest.hexdigest(),
                                      "paragraphs": counts["paragraphs"] - start}) + "\n")

    for source, counts in stats.items():
        if not counts["files"]:
            raise ValueError(f"no {source} session files")
        counts["groups"] = len(groups[source])
        print(json.dumps({"source": source, **counts}), flush=True)
    for key, path in (("script", Path(__file__)), ("documents", output / "documents.jsonl"),
                      ("sources", output / "sources.jsonl")):
        with path.open("rb") as file:
            summary[key + "_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    summary["filter"] = (
        "Visible assistant text only; exclude subagents, tools, reasoning, user records, code, "
        "paths, links, contacts, command prefixes and credential patterns. At least 12 Han and "
        "55% Han/alphanumeric per line; split at 384 characters; exact global paragraph deduplication."
    )
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="include a local .tar.zst session backup")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        prepare(Path(temporary), args.archive)
        Path(temporary).rename(args.output)


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        raise SystemExit(f"{type(error).__name__}: {error.strerror}") from error
