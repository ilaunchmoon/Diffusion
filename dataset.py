"""
数据集加载和处理
"""

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path


def get_transform(image_size):
    """
    获取数据转换
    
    Args:
        image_size: 目标图像大小
        
    Returns:
        转换组合
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Lambda(lambda t: (t * 2) - 1)  # 归一化到[-1, 1]
    ])


def reverse_transform(tensor):
    """
    反向转换,用于可视化
    
    Args:
        tensor: 归一化后的张量 [-1, 1]
        
    Returns:
        反归一化的张量 [0, 1]
    """
    return (tensor + 1) / 2


def get_dataloader(dataset_name, image_size, batch_size, data_root="./data", 
                   pin_memory=False, num_workers=0):
    """
    获取数据加载器
    
    Args:
        dataset_name: 数据集名称
        image_size: 图像大小
        batch_size: 批次大小
        data_root: 数据根目录
        pin_memory: 是否使用固定内存 (CUDA加速,MPS不支持)
        num_workers: 数据加载的工作进程数
        
    Returns:
        DataLoader对象
    """
    transform = get_transform(image_size)
    data_path = Path(data_root)
    data_path.mkdir(parents=True, exist_ok=True)
    
    # 支持的数据集
    if dataset_name.lower() == 'mnist':
        dataset = datasets.MNIST(
            root=data_path,
            train=True,
            download=True,
            transform=transform
        )
    elif dataset_name.lower() == 'fashion_mnist':
        dataset = datasets.FashionMNIST(
            root=data_path,
            train=True,
            download=True,
            transform=transform
        )
    elif dataset_name.lower() == 'cifar10':
        dataset = datasets.CIFAR10(
            root=data_path,
            train=True,
            download=True,
            transform=transform
        )
    elif dataset_name.lower() == 'celeba':
        dataset = datasets.CelebA(
            root=data_path,
            split='train',
            download=True,
            transform=transform
        )
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return dataloader