"""单一方法、单一种子的训练和可恢复检查点。"""
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import build_loaders, set_epoch
from .evaluate import epoch_pass, evaluate
from .io_utils import digest, fingerprint, operator_hash, read, save, state_hash
from .model import build_model, get_operator


def framework_version():
    base = Path(__file__).parent
    common = ["model.py", "data.py", "train.py", "evaluate.py", "pooling/windows.py"]
    return fingerprint({k: (base / k).read_text(encoding="utf-8") for k in common})


def train_one(config: dict, pool: str, seed: int, run_dir: Path, *, resume=False,
              raw=None, operator=None, device="cpu", mode="formal"):
    if operator is not None and mode == "formal":
        raise ValueError("正式实验必须从当前方法的源文件加载")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train, val, test, ids = build_loaders(config, seed, Path(config["data_dir"]), raw=raw)
    op = get_operator(pool) if operator is None else operator
    net = build_model(pool, operator=op)
    meta = dict(pool=pool, seed=seed, mode=mode, config=config, config_hash=fingerprint(config),
                split_hash=fingerprint(ids), initial_hash=state_hash(net), framework=framework_version(),
                operator_hash=operator_hash(op),
                device=str(device), hardware=torch.cuda.get_device_name() if str(device) == "cuda" else "CPU",
                torch_version=str(torch.__version__), numpy_version=np.__version__)
    net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config["learning_rate"])
    last, best = run_dir / "last.pt", run_dir / "best.pt"
    record = run_dir / "run.json"
    history, top, chosen = [], -1, 0
    if record.exists():
        old = read(record)
        if not resume or any(old.get(k) != v for k, v in meta.items()):
            raise ValueError(f"{run_dir} 已有不同配置或代码的实验，先另存旧目录")
        if old.get("complete") and all((run_dir / f).exists() for f in
                                      ["history.csv", "metrics.json", "predictions.csv", "best.pt"]):
            print(f"保留已完成的实验 {run_dir}")
            return read(run_dir / "metrics.json")
        if last.exists():
            state = torch.load(last, map_location="cpu", weights_only=True)
            net.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history, top, chosen = state["history"], state["top"], state["best_epoch"]
            if chosen and not best.exists():
                raise ValueError(f"{best} 缺失，不能恢复")
            print(f"从第 {len(history) + 1} 轮继续")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"目录 {run_dir} 非空，缺少 run.json，拒绝覆盖")
    save(record, dict(meta, complete=False, best_epoch=chosen))
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        set_epoch(train, seed, epoch)
        start = time.perf_counter()
        train_loss, train_acc = epoch_pass(net, train, optimizer=optimizer)
        val_loss, val_acc = epoch_pass(net, val)
        seconds = time.perf_counter() - start
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc, seconds=seconds))
        if val_acc > top:
            top, chosen = val_acc, epoch
            save(best, net.state_dict())
        save(last, dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                        history=history, top=top, best_epoch=chosen))
        save(run_dir / "history.csv", history)
        print(f"{pool}  seed={seed}  {epoch}/{config['epochs']}  "
              f"train={train_acc:.2%}  val={val_acc:.2%}  {seconds:.2f}s", flush=True)
    save(run_dir / "history.csv", history)
    save(record, dict(meta, complete=False, best_epoch=chosen))
    net.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
    results = evaluate(net, test, run_dir)
    save(record, dict(meta, best_epoch=chosen, complete=True, weights_hash=digest(best.read_bytes())))
    print(f"{pool}  seed={seed}  测试准确率={results['test_acc']:.2%}  最佳轮次={chosen}")
    return results
