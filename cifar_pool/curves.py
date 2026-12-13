"""四类曲线、耗时和三种方法的累计混淆矩阵。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io_utils import read, save


def plot_curves(run_dirs: list[Path], output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    groups, timing = {}, []
    for run in run_dirs:
        rows = read(run / "history.csv")
        groups.setdefault(run.parent.name, []).append(rows)
        total = sum(float(row["seconds"]) for row in rows)
        timing.append(dict(pool=run.parent.name, run=run.name, seconds=total,
                           seconds_per_epoch=total/len(rows)))
    save(output_dir / "time.csv", timing)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, key in zip(axes.flat, ["train_loss", "val_loss", "train_acc", "val_acc"]):
        for pool, histories in groups.items():
            data = np.array([[float(r[key]) for r in rows] for rows in histories])
            mean = data.mean(0)
            std = data.std(0, ddof=1) if len(data) > 1 else 0
            x = np.arange(1, len(mean)+1)
            ax.plot(x, mean, marker="." if len(mean)<5 else None, label=pool)
            ax.fill_between(x, mean-std, mean+std, alpha=.13)
        ax.set(title=key.replace("_", " ").title(), xlabel="Epoch")
        ax.legend()
        ax.grid(alpha=.15)
    fig.savefig(output_dir / "curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(pools, folder):
    fig, axes = plt.subplots(1, len(pools), figsize=(5*len(pools), 4.6), layout="constrained")
    for pool, ax in zip(pools, np.atleast_1d(axes)):
        matrix = np.loadtxt(folder / f"confusion_{pool}.csv", delimiter=",")
        fractions = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
        ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        for (r, c), val in np.ndenumerate(matrix):
            if val:
                ax.text(c, r, str(int(val)), ha="center", va="center", fontsize=7,
                        color="white" if fractions[r, c]>.55 else "black")
        ax.set(title=f"{pool} | counts across seeds", xlabel="Predicted", ylabel="True",
               xticks=range(10), yticks=range(10))
    fig.savefig(folder / "confusion.png", dpi=150)
    plt.close(fig)
