"""A 提供的窗口接口。每种池化只需要处理结果的最后两个维度。"""


def extract_windows(x, kernel_size: int = 2, stride: int = 2):
    """[N,C,H,W] -> [N,C,H_out,W_out,k,k]，不补边，保留求导关系。"""
    if x.ndim != 4 or not x.is_floating_point():
        raise ValueError("输入必须是四维浮点张量 [N,C,H,W]")
    if any(type(v) is not int or v <= 0 for v in (kernel_size, stride)):
        raise ValueError("窗口和步长必须为正整数")
    if kernel_size > min(x.shape[-2:]):
        raise ValueError("窗口不能大于输入")
    return x.unfold(2, kernel_size, stride).unfold(3, kernel_size, stride)
