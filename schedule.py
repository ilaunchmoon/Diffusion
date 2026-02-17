"""
噪声调度模块 - 定义不同的beta调度策略
"""

import torch


def cosine_beta_schedule(timesteps, s=0.008):
    """
    余弦调度 (Improved DDPM论文提出)
    
    Args:
        timesteps: 总时间步数
        s: 小偏移量,防止beta在0处过小
        
    Returns:
        beta值序列
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    """
    线性调度 (原始DDPM论文使用)
    
    Args:
        timesteps: 总时间步数
        beta_start: 起始beta值
        beta_end: 结束beta值
        
    Returns:
        beta值序列
    """
    return torch.linspace(beta_start, beta_end, timesteps)


def quadratic_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    """
    二次调度
    
    Args:
        timesteps: 总时间步数
        beta_start: 起始beta值
        beta_end: 结束beta值
        
    Returns:
        beta值序列
    """
    return torch.linspace(beta_start**0.5, beta_end**0.5, timesteps) ** 2


def sigmoid_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    """
    Sigmoid调度
    
    Args:
        timesteps: 总时间步数
        beta_start: 起始beta值
        beta_end: 结束beta值
        
    Returns:
        beta值序列
    """
    betas = torch.linspace(-6, 6, timesteps)
    return torch.sigmoid(betas) * (beta_end - beta_start) + beta_start


def get_beta_schedule(schedule_name, timesteps, **kwargs):
    """
    根据名称获取beta调度
    
    Args:
        schedule_name: 调度名称 ('linear', 'cosine', 'quadratic', 'sigmoid')
        timesteps: 总时间步数
        **kwargs: 其他参数
        
    Returns:
        beta值序列
    """
    schedules = {
        'linear': linear_beta_schedule,
        'cosine': cosine_beta_schedule,
        'quadratic': quadratic_beta_schedule,
        'sigmoid': sigmoid_beta_schedule
    }
    
    if schedule_name not in schedules:
        raise ValueError(f"未知的调度类型: {schedule_name}")
    
    return schedules[schedule_name](timesteps, **kwargs)