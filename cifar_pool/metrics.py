"""以原始编号对齐，汇总前拒绝条件不一致的实验。"""
import math
from pathlib import Path

import numpy as np

from .io_utils import digest, fingerprint, read, save


def aggregate(values):
    data = np.asarray(values, dtype=float)
    return float(data.mean()), float(data.std(ddof=1)) if len(values) > 1 else 0.0


def inspect_run(folder, *, config, pool, seed, mode):
    meta = read(folder / "run.json")
    if (not meta["complete"] or meta["mode"] != mode or meta["config_hash"] != fingerprint(config)
            or meta["config"] != config or (meta["pool"], meta["seed"]) != (pool, seed)):
        raise ValueError(f"{folder} 的设置、方法或种子不匹配，或训练未完成")
    if digest((folder / "best.pt").read_bytes()) != meta["weights_hash"]:
        raise ValueError(f"{folder} 权重文件不匹配")
    hist = read(folder / "history.csv")
    if [int(r["epoch"]) for r in hist] != list(range(1, config["epochs"] + 1)):
        raise ValueError(f"{folder} 日志轮次不连续")
    for line in hist:
        for key in ("train_loss", "val_loss", "train_acc", "val_acc", "seconds"):
            value = float(line[key])
            if not math.isfinite(value) or value < 0 or (key.endswith("_acc") and value > 1):
                raise ValueError(f"{folder} 第 {line['epoch']} 轮的 {key} 非法")
    best = max(hist, key=lambda r: float(r["val_acc"]))
    stats = read(folder / "metrics.json")
    if not math.isfinite(stats["test_loss"]) or stats["test_loss"] < 0:
        raise ValueError(f"{folder} 测试损失异常")
    if int(best["epoch"]) != stats["best_epoch"] or meta["best_epoch"] != stats["best_epoch"]:
        raise ValueError(f"{folder} 最佳轮次不匹配")
    rows = sorted(read(folder / "predictions.csv"), key=lambda r: int(r["sample_id"]))
    if [int(r["sample_id"]) for r in rows] != list(range(config["split"]["test"])):
        raise ValueError(f"{folder} 测试编号缺失或重复")
    y = np.array([int(r["true_label"]) for r in rows])
    p = np.array([int(r["pred_label"]) for r in rows])
    if (np.any((y < 0) | (y > 9) | (p < 0) | (p > 9))
            or any(not 0 <= float(r["confidence"]) <= 1 for r in rows)):
        raise ValueError(f"{folder} 类别或置信度异常")
    if not math.isclose((y == p).mean(), stats["test_acc"], abs_tol=1e-8):
        raise ValueError(f"{folder} 准确率与逐条预测不匹配")
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (y, p), 1)
    return meta, dict(pool=pool, seed=seed, **stats, seconds=sum(float(r["seconds"]) for r in hist)), matrix, y, p


def summarize(run_dirs: list[Path], output_dir: Path, *, config, mode):
    pools, seeds = config["pooling"], config["seeds"]
    all_rows, matrices, predictions, initial, versions = [], {}, {}, {}, {}
    baseline = labels = None
    for folder in run_dirs:
        pool = folder.parent.name
        seed = int(folder.name.removeprefix("seed_"))
        meta, row, mat, truth, pred = inspect_run(folder, config=config, pool=pool, seed=seed, mode=mode)
        group = meta["framework"], meta["split_hash"]
        if baseline is not None and (group != baseline or not np.array_equal(labels, truth)):
            raise ValueError(f"{folder} 公共代码、划分或标签不一致")
        baseline, labels = group, truth
        if initial.setdefault(seed, meta["initial_hash"]) != meta["initial_hash"]:
            raise ValueError(f"种子 {seed} 的初始权重不一致")
        if versions.setdefault(pool, meta["operator_hash"]) != meta["operator_hash"]:
            raise ValueError(f"{pool} 不同种子所用算子不一致")
        all_rows.append(row)
        matrices[pool, seed] = mat
        predictions[pool, seed] = pred
    if set(predictions) != {(p, s) for p in pools for s in seeds} or len(all_rows) != len(predictions):
        raise ValueError("三组实验不完整或有重复")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, classes, cases = [], [], []
    for pool in pools:
        info = dict(pool=pool)
        for field in ("test_acc", "test_loss", "best_epoch", "seconds"):
            values = [r[field] for r in all_rows if r["pool"] == pool]
            info[field + "_mean"], info[field + "_std"] = aggregate(values)
        summary.append(info)
        summed = sum(matrices[pool, s] for s in seeds)
        for label, row in enumerate(summed):
            classes.append(dict(pool=pool, label=label, accuracy=row[label]/row.sum() if row.sum() else ""))
        np.savetxt(output_dir / f"confusion_{pool}.csv", summed, fmt="%d", delimiter=",")
    for seed in seeds:
        examples = {key: 0 for key in ("correct", "mixed", "wrong")}
        for i, true in enumerate(labels):
            guesses = {key: int(predictions[key, seed][i]) for key in pools}
            hits = sum(value == true for value in guesses.values())
            group = "correct" if hits == len(pools) else "wrong" if not hits else "mixed"
            if examples[group] < 3:
                cases.append(dict(seed=seed, sample_id=i, group=group, true_label=true, **guesses))
                examples[group] += 1
    for name, rows in [("runs", all_rows), ("summary", summary), ("classes", classes), ("cases", cases)]:
        save(output_dir / (name + ".csv"), rows)
    return cases
