"""相同输入的算子对照和训练后响应对照。"""
from pathlib import Path

import torch

from .io_utils import read
from .model import build_model


@torch.no_grad()
def capture_features(model, images, layer: str):
    module = getattr(model, layer)
    captured = {}

    def hook(_module, inputs, output):
        captured.update(before=inputs[0].detach().cpu(), after=output.detach().cpu())

    handle = module.register_forward_hook(hook)
    training = model.training
    try:
        model.eval()
        model(images)
    finally:
        handle.remove()
        model.train(training)
    return captured


def plot_features(features: dict, sample_ids: list[int], output_dir: Path):
    from .curves import plt
    output_dir.mkdir(parents=True, exist_ok=True)
    originals = features["images"].permute(0, 2, 3, 1).add(1).div(2).clamp(0, 1)
    for kind in ("same_input", "trained"):
        maps = features[kind]
        for scale in ("shared", "individual"):
            fig, axes = plt.subplots(len(sample_ids), len(maps)+1, squeeze=False,
                                     figsize=(2.2*(len(maps)+1), 2.25*len(sample_ids)+.6),
                                     layout="constrained")
            fig.suptitle(f"{features['layer']} | {kind} | {scale} scale | seed {features['seed']}")
            for i, idx in enumerate(sample_ids):
                axes[i, 0].imshow(originals[i])
                axes[i, 0].set_title(f"ID {idx} / true {features['labels'][i]}")
                upper = max(float(m[i].max()) for m in maps.values())
                for ax, (pool, image) in zip(axes[i, 1:], maps.items()):
                    top = upper if scale == "shared" else float(image[i].max())
                    ax.imshow(image[i], cmap="magma", vmin=0, vmax=max(top, 1e-8),
                              interpolation="nearest")
                    ax.set_title(f"{pool}  [0, {top:.2f}]", fontsize=10)
                for ax in axes[i]:
                    ax.set_axis_off()
            fig.savefig(output_dir / f"{features['layer']}_{kind}_{scale}.png", dpi=130)
            plt.close(fig)


@torch.no_grad()
def visualize(folders, dataset, cases, output_dir, operators):
    seed = read(folders[0] / "run.json")["seed"]
    # 让三类案例都有机会展示，避免前几个编号恰好都属于同一类。
    ids = []
    for group in ("correct", "mixed", "wrong"):
        ids.extend([r["sample_id"] for r in cases if r["seed"] == seed and r["group"] == group][:2])
    batch = [dataset[i] for i in ids]
    images = torch.stack([r[0] for r in batch])
    labels = [r[1] for r in batch]
    models = {}
    for folder in folders:
        meta = read(folder / "run.json")
        if meta["seed"] != seed:
            continue
        pool = meta["pool"]
        net = build_model(pool, operator=operators[pool])
        net.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
        models[pool] = net.eval()
    for layer in ("pool1", "pool2", "pool3"):
        raw = {p: capture_features(net, images, layer) for p, net in models.items()}
        # 固定第一种模型的同一输入和同一通道，依据平均激活选择通道。
        source = next(iter(raw))
        x = raw[source]["before"]
        channel = int(x.mean((0, 2, 3)).argmax())
        one = x[:, channel:channel+1]
        same = {f"{source} ch{channel}": one[:, 0]}
        same.update({p: op(one, 2, 2)[:, 0] for p, op in operators.items()})
        trained = {p: pair["after"].abs().mean(1) for p, pair in raw.items()}
        plot_features(dict(images=images, labels=labels, layer=layer, seed=seed,
                           same_input=same, trained=trained), ids, output_dir)
