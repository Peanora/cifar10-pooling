"""CIFAR-10 固定分层划分，随机增强与模型运算使用独立的种子。"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def split_indices(labels, split):
    if split["train"] % 10 or split["val"] % 10:
        raise ValueError("分层划分要求训练和验证数量能被 10 整除")
    labels = np.asarray(labels)
    rng = np.random.default_rng(split["seed"])
    train, val = [], []
    t, v = split["train"] // 10, split["val"] // 10
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) < t + v:
            raise ValueError(f"类别 {label} 样本不足")
        val.extend(indices[:v].tolist())
        train.extend(indices[v:v+t].tolist())
    return train, val


class Images(Dataset):
    def __init__(self, raw, ids, augment=False):
        self.raw, self.ids, self.augment = raw, ids, augment
        self.rng = torch.Generator()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        idx = self.ids[index]
        x = torch.from_numpy(self.raw.data[idx]).permute(2, 0, 1)
        if self.augment:
            top, left = torch.randint(9, (2,), generator=self.rng).tolist()
            x = torch.nn.functional.pad(x, (4, 4, 4, 4))[:, top:top+32, left:left+32]
            if torch.rand((), generator=self.rng).item() < 0.5:
                x = x.flip(2)
        return x.float().div_(127.5).sub_(1), int(self.raw.targets[idx]), idx


def set_epoch(loader, seed, epoch):
    # 每轮独立确定洗牌与增强顺序，恢复训练时不需要重放前几轮。
    loader.generator.manual_seed(seed * 10000 + epoch)
    loader.dataset.rng.manual_seed(seed * 10000 + epoch + 100000000)


def raw_data(root):
    from torchvision.datasets import CIFAR10
    return (CIFAR10(root, train=True, download=True),
            CIFAR10(root, train=False, download=False))


def build_loaders(config: dict, seed: int, data_dir: Path, *, raw=None):
    train_raw, test_raw = raw if raw is not None else raw_data(data_dir)
    split = config["split"]
    train, val = split_indices(train_raw.targets, split)
    ids = {"train": train, "val": val, "test": list(range(split["test"]))}
    if len(test_raw.targets) < split["test"]:
        raise ValueError("测试集样本不足")
    loaders = []
    for key, indices in ids.items():
        dataset = Images(test_raw if key == "test" else train_raw, indices, key == "train")
        loaders.append(DataLoader(dataset, batch_size=config["batch_size"],
                                  shuffle=key == "train", generator=torch.Generator().manual_seed(seed),
                                  num_workers=0, pin_memory=torch.cuda.is_available()))
    set_epoch(loaders[0], seed, 1)
    return (*loaders, ids)
