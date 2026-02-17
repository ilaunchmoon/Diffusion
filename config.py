"""
配置文件 - 存储所有超参数和配置
"""

class DiffusionConfig:

    """扩散模型配置"""
    
    # 时间步数
    timesteps = 3000
    
    # 噪声调度类型: 'linear', 'cosine', 'quadratic', 'sigmoid'
    beta_schedule = 'sigmoid'
    
    # 线性调度参数
    beta_start = 0.0001
    beta_end = 0.02
    
    # 余弦调度参数
    cosine_s = 0.008


class ModelConfig:
    """U-Net模型配置"""
    
    # 基础维度
    dim = 64
    
    # 初始维度
    init_dim = None
    
    # 输出维度
    out_dim = None
    
    # 维度倍数 (用于多尺度)
    dim_mults = (1, 2, 4, 8)
    
    # 输入通道数 (RGB=3, 灰度=1)
    # Fashion-MNIST, MNIST 使用 1, CIFAR-10, CelebA 使用 3
    channels = 1
    
    # 是否使用自条件
    self_condition = False
    
    # ResNet块的组数
    resnet_block_groups = 4


class TrainingConfig:
    """训练配置"""
    
    # 批次大小
    batch_size = 128
    
    # 训练轮数
    epochs = 20
    
    # 学习率
    learning_rate = 1e-3
    
    # 保存模型的间隔
    save_and_sample_every = 2000
    
    # 结果保存路径
    results_folder = "./results"
    
    # 设备 (None表示自动检测, 也可以指定 'cuda', 'mps', 'cpu')
    device = None  # 自动检测: CUDA > MPS > CPU


class DataConfig:
    """数据配置"""
    
    # 数据集名称
    dataset_name = "cifar10"
    
    # 图像大小
    image_size = 28
    
    # 数据集根目录
    data_root = "./data"