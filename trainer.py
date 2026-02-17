"""
训练器模块
"""

import torch
from torch.optim import Adam
from pathlib import Path
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

from dataset import reverse_transform


class Trainer:
    """扩散模型训练器"""
    
    def __init__(
        self,
        diffusion,
        dataloader,
        device,
        lr=1e-3,
        results_folder='./results',
        save_and_sample_every=1000
    ):
        """
        初始化训练器
        
        Args:
            diffusion: GaussianDiffusion对象
            dataloader: 数据加载器
            device: 设备
            lr: 学习率
            results_folder: 结果保存目录
            save_and_sample_every: 每隔多少步保存和采样
        """
        self.diffusion = diffusion
        self.dataloader = dataloader
        self.device = device
        
        self.optimizer = Adam(diffusion.model.parameters(), lr=lr)
        
        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(parents=True, exist_ok=True)
        
        self.save_and_sample_every = save_and_sample_every
        self.step = 0
    
    def train_step(self, batch):
        """
        单步训练
        
        Args:
            batch: 数据批次
            
        Returns:
            损失值
        """
        self.optimizer.zero_grad()
        
        # 获取数据
        images = batch[0].to(self.device) if isinstance(batch, (list, tuple)) else batch.to(self.device)
        batch_size = images.shape[0]
        
        # 随机采样时间步
        t = torch.randint(0, self.diffusion.timesteps, (batch_size,), device=self.device).long()
        
        # 计算损失
        loss = self.diffusion.p_losses(images, t)
        
        # 反向传播
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def sample_and_save(self, num_samples=64):
        """
        采样并保存图像
        
        Args:
            num_samples: 采样数量
        """
        # 获取图像尺寸
        sample_batch = next(iter(self.dataloader))
        sample_images = sample_batch[0] if isinstance(sample_batch, (list, tuple)) else sample_batch
        channels = sample_images.shape[1]
        image_size = sample_images.shape[2]
        
        # 采样
        samples = self.diffusion.sample(
            batch_size=num_samples,
            channels=channels,
            image_size=image_size,
            device=self.device
        )
        
        # 保存最终样本
        final_samples = samples[-1]
        final_samples = reverse_transform(final_samples)
        
        # 可视化
        fig, axes = plt.subplots(8, 8, figsize=(12, 12))
        for i, ax in enumerate(axes.flat):
            if i < num_samples:
                img = final_samples[i].permute(1, 2, 0).cpu().numpy()
                if channels == 1:
                    ax.imshow(img.squeeze(), cmap='gray')
                else:
                    ax.imshow(img)
            ax.axis('off')
        
        plt.tight_layout()
        save_path = self.results_folder / f'sample_{self.step}.png'
        plt.savefig(save_path)
        print(f"样本已保存到: {save_path}")
        plt.close()  # 关闭图形,不显示(只保存)
    
    def save_model(self):
        """保存模型"""
        torch.save(
            self.diffusion.model.state_dict(),
            self.results_folder / f'model_{self.step}.pt'
        )
    
    def train(self, epochs):
        """
        完整训练流程
        
        Args:
            epochs: 训练轮数
        """
        self.diffusion.model.train()
        
        for epoch in range(epochs):
            pbar = tqdm(self.dataloader, desc=f'Epoch {epoch+1}/{epochs}')
            
            for batch in pbar:
                loss = self.train_step(batch)
                
                pbar.set_postfix({'loss': f'{loss:.4f}'})
                
                self.step += 1
                
                # 定期保存和采样
                if self.step % self.save_and_sample_every == 0:
                    print(f"\n步骤 {self.step}: 采样和保存...")
                    self.sample_and_save()
                    self.save_model()
        
        # 训练结束后最终采样
        print("训练完成!最终采样...")
        self.sample_and_save()
        self.save_model()