"""D · L2 范数池化。接口草案，未实现。"""


def l2_pool(x, kernel_size: int = 2, stride: int = 2):
    """对每个窗口求平方和的平方根，处理全零窗口的梯度。"""
    raise NotImplementedError("l2_pool 尚未实现")
