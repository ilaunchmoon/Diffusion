"""
采样脚本 - 从训练好的模型生成图像
"""

import torch
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

from config import DiffusionConfig, ModelConfig, DataConfig
from auto_config import auto_configure
from device_utils import get_device, print_device_info
from unet import Unet
from diffusion import GaussianDiffusion
from dataset import reverse_transform


def load_model(checkpoint_path, device, dataset_name):
    """
    加载训练好的模型
    
    Args:
        checkpoint_path: 模型检查点路径
        device: 设备
        dataset_name: 数据集名称(用于自动配置)
        
    Returns:
        加载了权重的模型
    """
    # 使用自动配置以匹配训练时的配置
    auto_config = auto_configure(dataset_name)
    channels = auto_config['channels']
    dim_mults = auto_config.get('dim_mults', ModelConfig.dim_mults)
    
    model = Unet(
        dim=ModelConfig.dim,
        init_dim=ModelConfig.init_dim,
        out_dim=ModelConfig.out_dim,
        dim_mults=dim_mults,  # 使用自动配置的维度倍数
        channels=channels,    # 使用自动配置的通道数
        self_condition=ModelConfig.self_condition,
        resnet_block_groups=ModelConfig.resnet_block_groups,
    ).to(device)
    
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    
    return model


def sample_images(model, num_samples, output_path, device, dataset_name):
    """
    生成图像样本
    
    Args:
        model: 训练好的模型
        num_samples: 生成图像数量
        output_path: 输出路径
        device: 设备
        dataset_name: 数据集名称
    """
    # 使用自动配置获取正确的图像尺寸和通道数
    auto_config = auto_configure(dataset_name)
    channels = auto_config['channels']
    image_size = auto_config['image_size']
    
    # 创建扩散过程
    diffusion = GaussianDiffusion(
        model=model,
        timesteps=DiffusionConfig.timesteps,
        beta_schedule=DiffusionConfig.beta_schedule,
        beta_start=DiffusionConfig.beta_start,
        beta_end=DiffusionConfig.beta_end,
        cosine_s=DiffusionConfig.cosine_s
    )
    
    print(f"生成 {num_samples} 个样本...")
    print(f"图像尺寸: {image_size}x{image_size}, 通道数: {channels}")
    
    # 采样
    samples = diffusion.sample(
        batch_size=num_samples,
        channels=channels,
        image_size=image_size,
        device=device
    )
    
    # 获取最终样本
    final_samples = samples[-1]
    final_samples = reverse_transform(final_samples)
    
    # 确保输出目录存在
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 可视化
    n_rows = int(num_samples ** 0.5)
    n_cols = (num_samples + n_rows - 1) // n_rows
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 2))
    axes = axes.flatten() if num_samples > 1 else [axes]
    
    for i, ax in enumerate(axes):
        if i < num_samples:
            img = final_samples[i].permute(1, 2, 0).cpu().numpy()
            if channels == 1:
                ax.imshow(img.squeeze(), cmap='gray')
            else:
                ax.imshow(img)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"样本已保存到: {output_path}")
    plt.close()


def visualize_diffusion_process(model, num_steps=10, output_path='diffusion_process.png', device='cuda', dataset_name='fashion_mnist'):
    """
    可视化扩散过程
    
    Args:
        model: 训练好的模型
        num_steps: 显示的步数
        output_path: 输出路径
        device: 设备
        dataset_name: 数据集名称
    """
    # 使用自动配置
    auto_config = auto_configure(dataset_name)
    channels = auto_config['channels']
    image_size = auto_config['image_size']
    
    diffusion = GaussianDiffusion(
        model=model,
        timesteps=DiffusionConfig.timesteps,
        beta_schedule=DiffusionConfig.beta_schedule,
        beta_start=DiffusionConfig.beta_start,
        beta_end=DiffusionConfig.beta_end,
        cosine_s=DiffusionConfig.cosine_s
    )
    
    print(f"可视化扩散过程...")
    
    # 采样完整过程
    all_samples = diffusion.sample(
        batch_size=1,
        channels=channels,
        image_size=image_size,
        device=device
    )
    
    # 确保输出目录存在
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 选择要显示的步骤
    step_indices = torch.linspace(0, len(all_samples) - 1, num_steps).long()
    
    fig, axes = plt.subplots(1, num_steps, figsize=(num_steps * 2, 2))
    
    for i, idx in enumerate(step_indices):
        img = all_samples[idx][0].permute(1, 2, 0).cpu().numpy()
        img = reverse_transform(torch.tensor(img)).numpy()
        
        if channels == 1:
            axes[i].imshow(img.squeeze(), cmap='gray')
        else:
            axes[i].imshow(img)
        
        axes[i].set_title(f't={idx.item()}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"扩散过程已保存到: {output_path}")
    plt.close()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='从扩散模型采样')
    parser.add_argument('--checkpoint', type=str, required=True,
                      help='模型检查点路径')
    parser.add_argument('--num_samples', type=int, default=64,
                      help='生成样本数量')
    parser.add_argument('--output', type=str, default='./sample_out/samples.png',
                      help='输出文件路径')
    parser.add_argument('--visualize_process', action='store_true',
                      help='是否可视化扩散过程')
    parser.add_argument('--device', type=str, default=None,
                      help='计算设备 (auto/cuda/mps/cpu), 默认auto自动检测')
    parser.add_argument('--dataset', type=str, default=None,
                      help='数据集名称 (用于自动配置), 默认使用config.py中的配置')
    
    args = parser.parse_args()
    
    # 确定数据集名称
    dataset_name = args.dataset if args.dataset else DataConfig.dataset_name
    
    # 智能设备检测
    device, device_name = get_device(args.device)
    print_device_info(device, device_name)
    
    # 加载模型
    print(f"\n加载模型: {args.checkpoint}")
    print(f"使用数据集配置: {dataset_name}")
    model = load_model(args.checkpoint, device, dataset_name)
    
    # 生成样本
    sample_images(model, args.num_samples, args.output, device, dataset_name)
    
    # 可视化扩散过程
    if args.visualize_process:
        # 确保在 sample_out 目录下
        process_output = Path(args.output).parent / 'diffusion_process.png'
        visualize_diffusion_process(model, device=device, dataset_name=dataset_name, output_path=str(process_output))


if __name__ == "__main__":
    main()