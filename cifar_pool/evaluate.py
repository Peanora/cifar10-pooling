"""统一评估逻辑。保留测试集原始编号供跨模型对照。"""
from pathlib import Path

import torch
from torch.nn import functional as F

from .io_utils import read, save


def epoch_pass(model, loader, *, optimizer=None, predictions=None):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    totals = torch.zeros(2, device=device)
    count = 0
    with torch.set_grad_enabled(training):
        for images, labels, ids in loader:
            x = images.to(device, non_blocking=True)
            y = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            totals[0] += loss.detach() * len(y)
            totals[1] += (logits.argmax(1) == y).sum()
            count += len(y)
            if predictions is not None:
                conf, pred = logits.softmax(1).max(1)
                for i, t, p, c in zip(ids.tolist(), labels.tolist(), pred.tolist(), conf.tolist()):
                    predictions.append(dict(sample_id=i, true_label=t, pred_label=p, confidence=c))
    if not count or not torch.isfinite(totals).all():
        raise ValueError("数据为空或损失异常，停止本次实验")
    loss_sum, correct = totals.tolist()
    return loss_sum / count, correct / count


def evaluate(model, test_loader, run_dir: Path):
    predictions = []
    loss, accuracy = epoch_pass(model, test_loader, predictions=predictions)
    metrics = dict(test_loss=loss, test_acc=accuracy,
                   best_epoch=read(run_dir / "run.json")["best_epoch"])
    save(run_dir / "predictions.csv", predictions)
    save(run_dir / "metrics.json", metrics)
    return metrics
