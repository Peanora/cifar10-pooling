"""C · 独立测试集评估。接口草案，未实现。"""

from pathlib import Path


def evaluate(model, test_loader, run_dir: Path):
    """用选定权重记录测试指标与逐图预测，保留原始样本编号。"""
    raise NotImplementedError("evaluate 尚未实现")
