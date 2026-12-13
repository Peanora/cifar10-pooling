"""公共程序的离线回归测试，不依赖三位成员的算子。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from cifar_pool.checks import check_operator, reference
from cifar_pool.data import build_loaders
from cifar_pool.io_utils import read, save, state_hash
from cifar_pool.metrics import summarize
from cifar_pool.model import build_model
from cifar_pool.pooling.windows import extract_windows
from cifar_pool.run_all import pack
from cifar_pool.train import train_one
from cifar_pool import train


class FrameworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng = np.random.default_rng(23)
        cls.raw = tuple(SimpleNamespace(data=rng.integers(0, 256, (n,32,32,3), dtype=np.uint8),
                                        targets=list(range(10))*(n//10)) for n in (30, 10))
        cls.cfg = dict(data_dir="data", split=dict(seed=42, train=20, val=10, test=10),
                       seeds=[42], pooling=["max", "avg", "l2"], learning_rate=.001,
                       epochs=2, batch_size=8)

    def test_windows(self):
        x = torch.arange(9.).reshape(1,1,3,3).requires_grad_()
        w = extract_windows(x, 2, 1)
        self.assertEqual(tuple(w.shape), (1,1,2,2,2,2))
        self.assertEqual(w[0,0,-1,-1].tolist(), [[4.,5.],[7.,8.]])
        w.sum().backward()
        self.assertEqual(x.grad[0,0,1,1].item(), 4)
        for k,s in [(0,1), (4,1), (1,0)]:
            with self.assertRaises(ValueError):
                extract_windows(x,k,s)

    def test_same_batches(self):
        a, _, _, ids = build_loaders(self.cfg, 42, Path("."), raw=self.raw)
        b, _, _, _ = build_loaders(self.cfg, 42, Path("."), raw=self.raw)
        self.assertFalse(set(ids["train"]) & set(ids["val"]))
        self.assertEqual(len(ids["train"] + ids["val"]), 30)
        for x,y in zip(next(iter(a)), next(iter(b))):
            self.assertTrue(torch.equal(x,y))

    def test_equal_initial_weights(self):
        hashes = set()
        for name in self.cfg["pooling"]:
            torch.manual_seed(42)
            net = build_model(name, operator=reference(name))
            hashes.add(state_hash(net))
            self.assertEqual(net(torch.zeros(2,3,32,32)).shape, (2,10))
        self.assertEqual(len(hashes), 1)

    def test_checker_rejects_wrong_operation(self):
        with self.assertRaises(AssertionError):
            check_operator("avg", reference("max"))

    def test_resume_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = [root / "runs" / p / "seed_42" for p in self.cfg["pooling"]]
            def run(folder):
                name = folder.parent.name
                return train_one(self.cfg, name, 42, folder, raw=self.raw, resume=True,
                                 operator=reference(name), mode="test")
            full = root / "control" / "max" / "seed_42"
            run(full)
            # 在第二轮前模拟中断，恢复后与连续训练的权重逐项比较。
            original = train.set_epoch
            def interrupt(loader, seed, epoch):
                if epoch == 2:
                    raise InterruptedError
                original(loader, seed, epoch)
            with patch.object(train, "set_epoch", interrupt), self.assertRaises(InterruptedError):
                run(folders[0])
            for folder in folders:
                run(folder)
            def final_weights(path):
                return torch.load(path / "last.pt", weights_only=True)["model"]
            resumed = final_weights(folders[0])
            for k,v in final_weights(full).items():
                self.assertTrue(torch.equal(v, resumed[k]))
            self.assertEqual(len(read(folders[0]/"history.csv")), 2)
            pack(root, "max", self.cfg, "test")
            with ZipFile(root/"max_results.zip") as z:
                self.assertEqual(len(z.namelist()), 5)
                self.assertFalse(any("last.pt" in f for f in z.namelist()))
            summarize(folders, root/"metrics", config=self.cfg, mode="test")
            self.assertEqual(len(read(root/"metrics"/"summary.csv")), 3)
            with self.assertRaises(ValueError):
                summarize(folders, root/"metrics", config=self.cfg, mode="formal")
            broken = folders[0]/"predictions.csv"
            rows = read(broken)
            rows[1]["sample_id"] = rows[0]["sample_id"]
            save(broken, rows)
            with self.assertRaisesRegex(ValueError, "编号"):
                summarize(folders, root/"metrics", config=self.cfg, mode="test")
