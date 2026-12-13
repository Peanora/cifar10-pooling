"""D · L2 范数池化。输入 [[1, 3], [2, 9]] 时期望输出 √95。"""
from .windows import extract_windows


def l2_pool(x, kernel_size: int = 2, stride: int = 2):
    """只合并窗口的最后两维，保持前四维、设备、类型和自动求导。"""
    windows = extract_windows(x, kernel_size, stride)
    # TODO：使用基础张量操作计算L2 范数，并返回结果。
    raise NotImplementedError("l2_pool 尚未实现")
