"""A · 单组训练与恢复。接口草案，未实现。"""

from pathlib import Path


def train_one(config: dict, pool: str, seed: int, run_dir: Path, *, resume: bool = False):
    """记录每轮训练与验证结果并保存最佳权重、恢复状态。"""
    raise NotImplementedError("train_one 尚未实现")
