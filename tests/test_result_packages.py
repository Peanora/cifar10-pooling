"""正式结果包可以直接汇总，不得覆盖本机的 runs。"""
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from cifar_pool.run_all import FILES, result_source


class ResultPackages(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(pooling=["max", "avg", "l2"], seeds=[42, 123, 2026])

    def write_archives(self):
        for pool in self.cfg["pooling"]:
            with ZipFile(self.root / f"{pool}_results.zip", "w") as archive:
                for seed in self.cfg["seeds"]:
                    for name in FILES:
                        archive.writestr(f"runs/{pool}/seed_{seed}/{name}", f"{pool}-{seed}")

    def test_packages_override_stale_local_files_without_overwriting(self):
        local = self.root / "runs/max/seed_42/history.csv"
        local.parent.mkdir(parents=True)
        local.write_bytes(b"local")
        with result_source(self.root, self.cfg) as source:
            self.assertEqual(source, self.root)
        self.write_archives()
        with result_source(self.root, self.cfg) as source:
            for p in self.cfg["pooling"]:
                for s in self.cfg["seeds"]:
                    folder = source / "runs" / p / f"seed_{s}"
                    self.assertEqual((folder / "history.csv").read_text(), f"{p}-{s}")
        self.assertFalse(source.exists())
        self.assertEqual(local.read_bytes(), b"local")

    def test_partial_upload(self):
        (self.root / "max_results.zip").touch()
        with self.assertRaisesRegex(ValueError, "avg_results.zip"):
            with result_source(self.root, self.cfg):
                self.fail()

    def test_reject_extra_files(self):
        self.write_archives()
        with ZipFile(self.root / "avg_results.zip", "a") as archive:
            archive.writestr("local_notes.md", "private")
        with self.assertRaisesRegex(ValueError, "内容不匹配"):
            with result_source(self.root, self.cfg):
                self.fail()
