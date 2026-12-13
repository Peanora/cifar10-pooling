"""B · 最大值池化。输入 [[1, 3], [2, 9]] 时期望输出 9。"""
from .windows import extract_windows


def max_pool(x, kernel_size: int = 2, stride: int = 2):
    """只合并窗口的最后两维，保持前四维、设备、类型和自动求导。"""
    windows = extract_windows(x, kernel_size, stride)
    flattened = windows.flatten(start_dim=-2)
    return flattened.max(dim=-1).values
