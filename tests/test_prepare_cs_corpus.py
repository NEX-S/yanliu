import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@unittest.skipUnless(importlib.util.find_spec("opencc") and importlib.util.find_spec("pyarrow"),
                     "requires scripts/corpus-requirements.txt")
class ComputerScienceCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(SCRIPTS))
        import prepare_cs_corpus
        cls.mix = staticmethod(prepare_cs_corpus.mix)
        cls.manuals = staticmethod(prepare_cs_corpus.manuals)
        sys.path.pop(0)

    def test_validation_owns_duplicates_and_excluded_suffixes_do_not_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            shared = "这是独立验证用的文本。"
            sources = {
                "gnome-help": [("a", "启动终端。"), ("a", shared), ("b", "按键盘快捷键配置系统")],
                "debian-reference": [("c", shared)],
                "local-claude": [("d", "启动终端！"), ("d", "检查编译输出。")],
                "local-codex": [("e", "修订开发文档"), ("e", "本地系统安装完成之后，重启。")],
                "local-grok": [("f", "打开侧边栏"), ("f", "计算机" * 4001)],
                "synthetic-software": [("", "测试资源占用")],
            }
            counts = self.mix(sources, {"键盘快捷", "我们的系统安装完成之后"}, out)
            self.assertEqual(counts["local-grok"]["session_cap"], 1)
            self.assertEqual((out / "dev.txt").read_text().splitlines(), [shared])
            self.assertCountEqual((out / "train.txt").read_text().splitlines(), [
                "启动终端。", "检查编译输出。", "修订开发文档", "打开侧边栏", "测试资源占用"])

    def test_manual_ranges_skip_whole_sources_and_reject_changed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = folder / "train.txt"
            data.write_text("公开手册\n开发样本\n开发样本\n公开教程\n")
            (folder / "sources.json").write_text(json.dumps({
                "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                "sources": {"vue": {"first_line": 4, "paragraphs": 1},
                            "rust-book": {"first_line": 2, "paragraphs": 2},
                            "man": {"first_line": 1, "paragraphs": 1}}}))
            self.assertEqual(list(self.manuals(folder, {})), [("man", "", "公开手册"), ("vue", "", "公开教程")])
            data.write_text("改动")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                list(self.manuals(folder, {}))
