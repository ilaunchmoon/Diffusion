"""
工具函数模块
"""

import torch
import torch.nn.functional as F
from inspect import isfunction


def exists(x):
    """检查变量是否存在"""
    return x is not None


def default(val, d):
    """返回默认值"""
    if exists(val):
        return val
    return d() if isfunction(d) else d


def num_to_groups(num, divisor):
    """
    将数字分组
    
    Args:
        num: 要分组的总数
        divisor: 每组的大小
        
    Returns:
        分组后的列表
    """
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr


def extract(a, t, x_shape):
    """
    从张量a中提取索引t对应的值
    
    Args:
        a: 源张量
        t: 时间步索引
        x_shape: 目标形状
        
    Returns:
        提取并重塑后的张量
    """
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)