"""
工具函数：设备选择
"""
import torch


def get_device(preferred: str = None) -> torch.device:
    """
    获取计算设备。
    Args:
        preferred: 如 "cuda:0"；为 None 时自动选择 GPU 或 CPU
    """
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
