"""一个入口完成单方法训练、自动打包或汇总。"""
import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

import torch

from .checks import check_operator, reference
from .data import Images, raw_data
from .features import visualize
from .io_utils import operator_hash, read
from .metrics import inspect_run, summarize
from .model import get_operator
from .train import framework_version, train_one

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "experiment.json"
FILES = ("best.pt", "run.json", "history.csv", "metrics.json", "predictions.csv")


def pack(root, pool, config, mode):
    archive = root / f"{pool}_results.zip"
    tmp = archive.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as bundle:
        for seed in config["seeds"]:
            folder = root / "runs" / pool / f"seed_{seed}"
            inspect_run(folder, config=config, pool=pool, seed=seed, mode=mode)
            for file in FILES:
                bundle.write(folder / file, (folder / file).relative_to(root).as_posix())
    tmp.replace(archive)
    print(f"结果包 {archive}")


@contextmanager
def result_source(root, config):
    """优先使用完整的三份交付包，解包到临时目录，不覆盖本机训练记录。"""
    archives = {p: root / f"{p}_results.zip" for p in config["pooling"]}
    if not any(p.exists() for p in archives.values()):
        yield root  # 兼容原有的本地 runs/ 目录
        return
    missing = [p.name for p in archives.values() if not p.is_file()]
    if missing:
        raise ValueError("还缺结果包：" + "、".join(missing))
    with TemporaryDirectory(prefix="cifar-results-") as temp:
        source = Path(temp)
        for pool, path in archives.items():
            expected = {f"runs/{pool}/seed_{s}/{file}" for s in config["seeds"] for file in FILES}
            with ZipFile(path) as archive:
                entries = archive.infolist()
                if len(entries) != len(expected) or set(archive.namelist()) != expected:
                    raise ValueError(f"{path.name} 内容不匹配，请用正式训练命令重新打包")
                # 只按本地约定的路径写文件，拒绝多余条目和异常体积。
                if sum(e.file_size for e in entries) > 128 * 1024 * 1024:
                    raise ValueError(f"{path.name} 解压体积异常")
                for name in expected:
                    dest = source / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(archive.read(name))
        yield source


def check_custom(pool):
    try:
        op = get_operator(pool)
        check_operator(pool, op)
        return op
    except NotImplementedError as exc:
        raise ValueError(f"请先实现 cifar_pool/pooling/{pool}_pool.py。"
                         "若只验证公共框架，请用 --smoke。") from exc


def report(root, config, mode, operators, raw, *, source=None):
    from .curves import plot_confusion, plot_curves
    paths = [(source or root) / "runs" / p / f"seed_{s}" for p in operators for s in config["seeds"]]
    missing = [str(p) for p in paths if not (p / "metrics.json").exists()]
    if missing:
        raise ValueError("缺少实验结果，请先拉取三份正式结果包：\n" + "\n".join(missing))
    for path in paths:
        meta = read(path / "run.json")
        if meta["framework"] != framework_version():
            raise ValueError(f"{path} 使用了不同的公共代码，请先核对版本")
        op = operators[path.parent.name]
        if operator_hash(op) != meta["operator_hash"]:
            raise ValueError(f"{path} 算子与训练时不同，请使用同学交付的对应源文件")
    out = root / "outputs"
    cases = summarize(paths, out / "metrics", config=config, mode=mode)
    plot_curves(paths, out / "curves")
    plot_confusion(list(operators), out / "metrics")
    test_set = Images(raw[1], list(range(config["split"]["test"])))
    visualize(paths, test_set, cases, out / "features", operators)
    print(f"图表和统计结果：{out}")


def run_all(config_path: Path, output_dir: Path, *, pool=None, seeds=None, smoke=False,
            summary=False, device=None, raw=None):
    cfg = read(config_path)
    if (cfg["kernel_size"], cfg["stride"], cfg["optimizer"], cfg["selection"]) != (
            2, 2, "Adam", "highest_val_accuracy_earliest"):
        raise ValueError("本版公共框架固定使用 2×2、步长 2、Adam 和最早的最佳验证轮次")
    mode = "reference_smoke" if smoke else "formal"
    if smoke:
        cfg.update(epochs=2, batch_size=16, seeds=[42],
                   split=dict(train=80, val=20, test=32, seed=42))
    root = output_dir / "smoke" if smoke else output_dir
    methods = [pool] if pool else cfg["pooling"]
    chosen = seeds if seeds else cfg["seeds"]
    if len(set(chosen)) != len(chosen) or not set(chosen) <= set(cfg["seeds"]):
        raise ValueError("请从配置中的种子选择，不能重复")
    ops = {p: reference(p) if smoke else check_custom(p) for p in methods}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    if smoke:
        print("仅验证公共框架，内置参考算子 + 小样本。禁止作为正式成绩。")
    print(f"运行设备 {device}，输出目录 {root}", flush=True)
    if raw is None:
        raw = raw_data(ROOT / cfg["data_dir"])
    if not summary:
        for p in methods:
            for s in chosen:
                train_one(cfg, p, s, root / "runs" / p / f"seed_{s}", resume=True,
                          raw=raw, operator=ops[p] if smoke else None, mode=mode, device=device)
            if set(chosen) == set(cfg["seeds"]):
                pack(root, p, cfg, mode)
    if summary:
        with result_source(root, cfg) as source:
            report(root, cfg, mode, ops, raw, source=source)
    elif not pool and set(chosen) == set(cfg["seeds"]):
        report(root, cfg, mode, ops, raw)


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 池化对比")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pool", choices=["max", "avg", "l2"], help="只训练自己负责的方法")
    group.add_argument("--smoke", action="store_true", help="用内置算子做独立小样本试跑")
    group.add_argument("--summary", action="store_true", help="直接汇总根目录的三个正式结果包")
    group.add_argument("--check", choices=["max", "avg", "l2"], help="只检查选定算子的数值与梯度")
    parser.add_argument("--seeds", type=int, nargs="+", help="默认使用全部三个种子")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.seeds and not args.pool:
        parser.error("--seeds 仅可与 --pool 一起使用")
    try:
        if args.check:
            check_custom(args.check)
            print(f"{args.check} 算子通过输出和梯度检查")
            return
        run_all(CONFIG, ROOT, pool=args.pool, seeds=args.seeds, smoke=args.smoke,
                summary=args.summary, device=args.device)
    except (BadZipFile, ValueError, FileNotFoundError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
