"""
自动配置工具 - 根据数据集自动调整配置
"""


def get_dataset_info(dataset_name):
    """
    获取数据集信息
    
    Args:
        dataset_name: 数据集名称
        
    Returns:
        dict: 包含通道数和推荐图像大小的字典
    """
    dataset_configs = {
        'mnist': {
            'channels': 1,
            'image_size': 32,  # 改为32以便下采样
            'description': 'MNIST 手写数字数据集'
        },
        'fashion_mnist': {
            'channels': 1,
            'image_size': 32,  # 改为32以便下采样
            'description': 'Fashion-MNIST 服装数据集'
        },
        'cifar10': {
            'channels': 3,
            'image_size': 32,
            'description': 'CIFAR-10 图像分类数据集'
        },
        'celeba': {
            'channels': 3,
            'image_size': 64,
            'description': 'CelebA 人脸数据集'
        }
    }
    
    dataset_key = dataset_name.lower()
    if dataset_key not in dataset_configs:
        raise ValueError(
            f"未知数据集: {dataset_name}\n"
            f"支持的数据集: {', '.join(dataset_configs.keys())}"
        )
    
    return dataset_configs[dataset_key]


def auto_configure(dataset_name):
    """
    自动配置模型参数
    
    Args:
        dataset_name: 数据集名称
        
    Returns:
        dict: 配置字典
    """
    info = get_dataset_info(dataset_name)
    
    config = {
        'channels': info['channels'],
        'image_size': info['image_size'],
        'description': info['description']
    }
    
    # 根据图像大小调整模型维度和下采样层数
    if info['image_size'] == 32:
        config['dim'] = 64
        config['dim_mults'] = (1, 2, 4)  # 32->16->8->4 (3次下采样)
    elif info['image_size'] == 64:
        config['dim'] = 128
        config['dim_mults'] = (1, 2, 4, 8)  # 64->32->16->8->4 (4次下采样)
    else:
        config['dim'] = 64
        config['dim_mults'] = (1, 2, 4)
    
    return config


def print_config_summary(dataset_name):
    """
    打印配置摘要
    
    Args:
        dataset_name: 数据集名称
    """
    config = auto_configure(dataset_name)
    
    print("=" * 60)
    print("自动配置摘要")
    print("=" * 60)
    print(f"数据集: {config['description']}")
    print(f"图像大小: {config['image_size']} x {config['image_size']}")
    print(f"通道数: {config['channels']} ({'灰度' if config['channels'] == 1 else 'RGB'})")
    print(f"模型基础维度: {config['dim']}")
    print(f"维度倍数: {config['dim_mults']}")
    print(f"下采样次数: {len(config['dim_mults']) - 1}")
    print("=" * 60)