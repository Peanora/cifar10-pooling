"""同一套网络，仅导入当前选定的算子。"""
from importlib import import_module

import torch
from torch import nn


def get_operator(name):
    if name not in {"max", "avg", "l2"}:
        raise ValueError(f"未知方法 {name}")
    return getattr(import_module(f".pooling.{name}_pool", __package__), f"{name}_pool")


class Pool(nn.Module):
    def __init__(self, operator):
        super().__init__()
        self.operator = operator

    def forward(self, x):
        return self.operator(x, 2, 2)


class Classifier(nn.Module):
    def __init__(self, operator):
        super().__init__()
        channels = 3
        for i, width in enumerate((32, 64, 128), 1):
            block = nn.Sequential(nn.Conv2d(channels, width, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU())
            setattr(self, f"block{i}", block)
            setattr(self, f"pool{i}", Pool(operator))
            channels = width
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(2048, 256), nn.ReLU(), nn.Linear(256, 10))

    def forward(self, x):
        for i in range(1, 4):
            x = getattr(self, f"pool{i}")(getattr(self, f"block{i}")(x))
        return self.head(x)


def build_model(pool: str, *, operator=None):
    return Classifier(get_operator(pool) if operator is None else operator)
