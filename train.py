"""
主训练脚本
"""

import torch

from config import DiffusionConfig, ModelConfig, TrainingConfig, DataConfig
from auto_config import auto_configure, print_config_summary
from device_utils import get_device, print_device_info, get_device_config
from unet import Unet
from diffusion import GaussianDiffusion
from dataset import get_dataloader
from trainer import Trainer


def main():
    """主函数"""
    
    # 自动配置
    auto_config = auto_configure(DataConfig.dataset_name)
    print_config_summary(DataConfig.dataset_name)
    
    # 使用自动配置更新模型配置
    channels = auto_config['channels']
    image_size = auto_config.get('image_size', DataConfig.image_size)
    dim_mults = auto_config.get('dim_mults', ModelConfig.dim_mults)
    
    # 智能设备检测
    device, device_name = get_device(TrainingConfig.device)
    print_device_info(device, device_name)
    
    # 获取设备相关配置
    device_config = get_device_config(device)
    
    # 根据设备调整批次大小
    adjusted_batch_size = int(TrainingConfig.batch_size * device_config['batch_size_multiplier'])
    if adjusted_batch_size != TrainingConfig.batch_size:
        print(f"根据设备类型调整批次大小: {TrainingConfig.batch_size} → {adjusted_batch_size}")
    
    # 创建模型
    print("\n创建U-Net模型...")
    model = Unet(
        dim=ModelConfig.dim,
        init_dim=ModelConfig.init_dim,
        out_dim=ModelConfig.out_dim,
        dim_mults=dim_mults,  # 使用自动配置的维度倍数
        channels=channels,  # 使用自动检测的通道数
        self_condition=ModelConfig.self_condition,
        resnet_block_groups=ModelConfig.resnet_block_groups,
    ).to(device)
    
    # 计算参数量
    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {num_params:,}")
    
    # 创建扩散过程
    print("创建扩散过程...")
    diffusion = GaussianDiffusion(
        model=model,
        timesteps=DiffusionConfig.timesteps,
        beta_schedule=DiffusionConfig.beta_schedule,
        beta_start=DiffusionConfig.beta_start,
        beta_end=DiffusionConfig.beta_end,
        cosine_s=DiffusionConfig.cosine_s
    )
    
    # 加载数据
    print(f"\n加载数据集: {DataConfig.dataset_name}")
    dataloader = get_dataloader(
        dataset_name=DataConfig.dataset_name,
        image_size=image_size,  # 使用自动检测的图像大小
        batch_size=adjusted_batch_size,  # 使用调整后的批次大小
        data_root=DataConfig.data_root,
        pin_memory=device_config['pin_memory'],
        num_workers=device_config['num_workers']
    )
    
    print(f"数据集大小: {len(dataloader.dataset)}")
    print(f"批次大小: {adjusted_batch_size}")
    print(f"批次数量: {len(dataloader)}")
    
    # 创建训练器
    print("\n创建训练器...")
    trainer = Trainer(
        diffusion=diffusion,
        dataloader=dataloader,
        device=device,
        lr=TrainingConfig.learning_rate,
        results_folder=TrainingConfig.results_folder,
        save_and_sample_every=TrainingConfig.save_and_sample_every
    )
    
    # 开始训练
    print(f"\n开始训练 {TrainingConfig.epochs} 轮...")
    print("=" * 60)
    trainer.train(epochs=TrainingConfig.epochs)
    
    print("\n训练完成!")


if __name__ == "__main__":
    main()