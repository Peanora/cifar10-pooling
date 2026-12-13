"""训练前的轻量算子检查。内置参考方法只用于验证和隔离试跑。"""
import torch
from torch.nn import functional as F


def reference(name):
    # 参考版本使用 PyTorch 的内置算子，不会替代正式的自定义实现。
    return {"max": F.max_pool2d, "avg": F.avg_pool2d, "l2": reference_l2}[name]


def reference_l2(x, kernel_size, stride):
    return F.lp_pool2d(x, 2, kernel_size, stride)


def check_operator(name, op):
    gen = torch.Generator().manual_seed(21)
    for size, step in ((2, 2), (2, 1), (3, 2)):
        x = torch.randn((2, 3, 7, 8), generator=gen, requires_grad=True)
        z = x.detach().clone().requires_grad_()
        result = op(x, size, step)
        expected = reference(name)(z, size, step)
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
        result.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(x.grad, z.grad, atol=1e-5, rtol=1e-5)
    zero = torch.zeros(1, 1, 2, 2, requires_grad=True)
    out = op(zero, 2, 2)
    torch.testing.assert_close(out, torch.zeros_like(out))
    out.sum().backward()
    if zero.grad is None or not torch.isfinite(zero.grad).all():
        raise ValueError("全零窗口梯度异常")
    if name == "l2":
        torch.testing.assert_close(zero.grad, torch.zeros_like(zero))
