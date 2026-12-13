"""B · CIFAR-10 数据管线。接口草案，未实现。"""

from pathlib import Path


def build_loaders(config: dict, seed: int, data_dir: Path):
    """返回 train、val、test 加载器及可复核的划分索引。"""
    raise NotImplementedError("build_loaders 尚未实现")
