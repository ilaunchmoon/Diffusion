"""
扩散过程实现 - 前向和反向过程
"""

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from utils import extract
from schedule import get_beta_schedule


class GaussianDiffusion:
    """高斯扩散过程"""
    
    def __init__(
        self,
        model,
        timesteps=1000,
        beta_schedule='linear',
        beta_start=0.0001,
        beta_end=0.02,
        cosine_s=0.008
    ):
        """
        初始化扩散过程
        
        Args:
            model: 噪声预测模型
            timesteps: 总时间步数
            beta_schedule: beta调度类型
            beta_start: beta起始值
            beta_end: beta结束值
            cosine_s: 余弦调度参数
        """
        self.model = model
        self.timesteps = timesteps
        
        # 获取beta调度
        if beta_schedule == 'cosine':
            betas = get_beta_schedule(beta_schedule, timesteps, s=cosine_s)
        else:
            betas = get_beta_schedule(
                beta_schedule, timesteps, 
                beta_start=beta_start, beta_end=beta_end
            )
        
        # 预计算常量
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        
        # 前向过程的计算
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', 
                           torch.sqrt(1. - alphas_cumprod))
        
        # 反向过程的计算
        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / alphas))
        self.register_buffer('posterior_variance', 
                           betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod))
    
    def register_buffer(self, name, tensor):
        """注册缓冲区"""
        setattr(self, name, tensor)
    
    def q_sample(self, x_start, t, noise=None):
        """
        前向扩散过程 q(x_t | x_0)
        在任意时间步t对x_0添加噪声
        
        Args:
            x_start: 原始图像 [B, C, H, W]
            t: 时间步 [B]
            noise: 可选的噪声张量
            
        Returns:
            加噪后的图像 [B, C, H, W]
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_losses(self, x_start, t, noise=None):
        """
        计算训练损失
        
        Args:
            x_start: 原始图像 [B, C, H, W]
            t: 时间步 [B]
            noise: 可选的噪声张量
            
        Returns:
            损失值
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.model(x_noisy, t)
        
        loss = F.mse_loss(noise, predicted_noise)
        return loss
    
    @torch.no_grad()
    def p_sample(self, x, t, t_index):
        """
        反向采样单步 p(x_{t-1} | x_t)
        
        Args:
            x: 当前图像 [B, C, H, W]
            t: 时间步 [B]
            t_index: 时间步索引
            
        Returns:
            去噪后的图像 [B, C, H, W]
        """
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        
        # 预测均值
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * self.model(x, t) / sqrt_one_minus_alphas_cumprod_t
        )
        
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    @torch.no_grad()
    def p_sample_loop(self, shape, device):
        """
        完整的反向采样过程
        从纯噪声生成图像
        
        Args:
            shape: 输出图像形状 [B, C, H, W]
            device: 设备
            
        Returns:
            生成的图像序列
        """
        b = shape[0]
        # 从纯噪声开始
        img = torch.randn(shape, device=device)
        imgs = []
        
        for i in tqdm(reversed(range(0, self.timesteps)), 
                     desc='采样循环时间步', total=self.timesteps):
            img = self.p_sample(
                img, 
                torch.full((b,), i, device=device, dtype=torch.long),
                i
            )
            imgs.append(img.cpu())
        
        return imgs
    
    @torch.no_grad()
    def sample(self, batch_size, channels, image_size, device):
        """
        生成样本
        
        Args:
            batch_size: 批次大小
            channels: 通道数
            image_size: 图像大小
            device: 设备
            
        Returns:
            生成的图像
        """
        return self.p_sample_loop(
            shape=(batch_size, channels, image_size, image_size),
            device=device
        )