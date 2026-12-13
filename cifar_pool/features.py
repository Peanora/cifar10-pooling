"""D · 特征提取与可视化。接口草案，未实现。"""

from pathlib import Path


def capture_features(model, images, layer: str):
    """按层名取出池化前后的特征。"""
    raise NotImplementedError("capture_features 尚未实现")


def plot_features(features: dict, sample_ids: list[int], output_dir: Path):
    """生成同输入算子对照和已训练模型响应对照。"""
    raise NotImplementedError("plot_features 尚未实现")
