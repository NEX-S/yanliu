import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unicodedata
import unittest

if sys.version_info < (3, 14):
    raise unittest.SkipTest("agent archive import requires Python 3.14 zstd support")

from compression import zstd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_agent_corpus.py"
HIDDEN = "这句测试内容代表隐私材料绝不应该保留。"
CLAUDE = "春天到了，花园里的小草又重新长出来了。"
CODEX = "这座小镇坐落在群山之中，气候十分宜人。"
GROK = "今天大家一起到河边拍摄落日的美丽景色。"


def lines(*records):
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode()


def codex(text, **fields):
    return {"type": "response_item", "payload": {
        "type": "message", "role": "assistant", **fields,
        "content": [{"type": "output_text", "text": text}]}}


class AgentCorpusTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.output = self.home / "out"
        self.archive = self.home / "private-name.tar.zst"

    def local(self, name, data):
        path = self.home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def pack(self, entries):
        with tarfile.open(self.archive, "w:zst") as archive:
            for name, data in entries.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))

    def invoke(self, *args):
        return subprocess.run([sys.executable, SCRIPT, "--output", self.output, *args],
                              env={"HOME": str(self.home)}, capture_output=True, text=True)

    def test_archive_and_live_import_only_visible_text_across_sessions(self):
        meta = {"type": "session_meta", "payload": {"id": "private-name"}}
        child = {"type": "session_meta", "payload": {"id": "child", "source": {"subagent": {}}}}
        backup = zstd.compress(lines(meta, codex(CODEX, phase="final_answer"),
                                     codex(HIDDEN, channel="analysis"), codex(HIDDEN, role="user"),
                                     codex(HIDDEN, recipient="tool"), codex(HIDDEN, phase="reasoning")))
        claude = {"type": "assistant", "sessionId": "private-name", "message": {
            "role": "assistant", "content": [{"type": "text", "text": CLAUDE},
                                            {"type": "thinking", "text": HIDDEN},
                                            {"type": "tool_use", "text": HIDDEN}]}}
        grok = lines({"type": "reasoning", "content": HIDDEN},
                     {"type": "assistant", "channel": "analysis", "content": HIDDEN},
                     {"type": "assistant", "content": GROK, "tool_calls": [HIDDEN]},
                     {"type": "tool_result", "content": HIDDEN})
        self.pack({".claude-work/projects/p/log.jsonl": lines(claude),
                   ".claude/projects/p/subagents/a.jsonl": b"not a session",
                   ".codex/sessions/01/log.jsonl.zst": backup,
                   ".codex/sessions/02/child.jsonl": lines(child, meta, codex(HIDDEN)),
                   ".grok-work/sessions/p/a/chat_history.jsonl": grok,
                   ".grok/sessions/p/a/other.jsonl": b"not a session",
                   "../.grok/sessions/chat_history.jsonl": b"not a session"})
        added = "城市里的交通随着天气的变化渐渐繁忙起来。"
        self.local(".codex/sessions/other.jsonl", lines(meta, codex(CODEX), codex(added, phase="commentary")))
        self.local(".grok/sessions/p/a/chat_history.jsonl", grok)

        result = self.invoke("--archive", self.archive)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o700)
        paths = {p.name: p.read_text() for p in self.output.iterdir()}
        for private in (HIDDEN, "private-name", str(self.home)):
            self.assertNotIn(private, result.stdout + result.stderr + "".join(paths.values()))
        docs = [json.loads(line) for line in paths["documents.jsonl"].splitlines()]
        self.assertEqual([r["source"] for r in docs], ["local-claude", "local-codex", "local-grok", "local-codex"])
        self.assertEqual([r["text"] for r in docs],
                         [unicodedata.normalize("NFKC", s) for s in (CLAUDE, CODEX, GROK, added)])
        self.assertEqual(docs[1]["group"], docs[3]["group"])
        sources = [json.loads(line) for line in paths["sources.jsonl"].splitlines()]
        self.assertEqual(len(sources), 6)
        self.assertEqual(sources[1]["sha256"], hashlib.sha256(backup).hexdigest())
        summary = json.loads(paths["summary.json"])
        self.assertEqual(summary["archive_sha256"], hashlib.sha256(self.archive.read_bytes()).hexdigest())
        self.assertEqual(summary["sources"]["codex"]["duplicate_paragraphs"], 1)
        self.assertEqual(summary["sources"]["grok"]["duplicate_paragraphs"], 1)

    def test_local_only_filters_sensitive_lines_and_tolerates_live_partial_tail(self):
        text = "\n".join([CLAUDE, HIDDEN + "：/home/private-name", HIDDEN + "：密码是示例",
                          HIDDEN + " a@example.org", HIDDEN + " 138-0000-0000",
                          "> " + HIDDEN, "~~~", HIDDEN, "~~~"])
        self.local(".claude/projects/p/log.jsonl", lines(
            {"type": "assistant", "message": {"role": "assistant", "content": text}}))
        self.local(".codex/sessions/log.jsonl.zst", zstd.compress(lines(codex(CODEX))))
        self.local(".grok/sessions/p/log/chat_history.jsonl",
                   lines({"type": "user", "content": HIDDEN}, {"type": "assistant", "content": GROK})
                   + b'{"type":')
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        docs = (self.output / "documents.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["text"] for line in docs],
                         [unicodedata.normalize("NFKC", s) for s in (CLAUDE, CODEX, GROK)])
        self.assertIn('"incomplete_tail": 1', result.stdout)

    def test_corrupt_archive_record_fails_without_publishing_partial_output(self):
        self.pack({".codex/sessions/private-name.jsonl": lines(codex(CODEX)) + b'{"type":'})
        result = self.invoke("--archive", self.archive)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid codex record at line 2", result.stderr)
        self.assertNotIn("private-name", result.stderr)
        self.assertFalse(self.output.exists())
