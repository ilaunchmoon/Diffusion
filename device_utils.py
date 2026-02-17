"""
设备检测工具 - 自动检测并选择最佳计算设备
"""

import torch


def get_device(prefer_device=None):
    """
    自动检测并返回最佳可用设备
    
    优先级: CUDA > MPS > CPU
    
    Args:
        prefer_device: 用户指定的首选设备 (可选)
                      如果指定且可用,则使用该设备
                      
    Returns:
        torch.device: 可用的设备对象
        str: 设备名称
    """
    # 如果用户指定了设备
    if prefer_device is not None:
        prefer_device = prefer_device.lower()
        
        # 检查指定设备是否可用
        if prefer_device == 'cuda' and torch.cuda.is_available():
            device = torch.device('cuda')
            device_name = f'CUDA ({torch.cuda.get_device_name(0)})'
            return device, device_name
        
        elif prefer_device == 'mps' and torch.backends.mps.is_available():
            device = torch.device('mps')
            device_name = 'MPS (Apple Silicon)'
            return device, device_name
        
        elif prefer_device == 'cpu':
            device = torch.device('cpu')
            device_name = 'CPU'
            return device, device_name
        
        else:
            print(f"⚠️  警告: 指定的设备 '{prefer_device}' 不可用,将自动选择")
    
    # 自动检测最佳设备
    # 优先级: CUDA > MPS > CPU
    
    if torch.cuda.is_available():
        device = torch.device('cuda')
        device_name = f'CUDA ({torch.cuda.get_device_name(0)})'
        return device, device_name
    
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        device_name = 'MPS (Apple Silicon)'
        return device, device_name
    
    else:
        device = torch.device('cpu')
        device_name = 'CPU'
        return device, device_name


def print_device_info(device, device_name):
    """
    打印设备信息
    
    Args:
        device: torch.device对象
        device_name: 设备名称
    """
    print("=" * 60)
    print("设备信息")
    print("=" * 60)
    print(f"使用设备: {device_name}")
    
    if device.type == 'cuda':
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"GPU 数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            # 显示显存信息
            total_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"    显存: {total_memory:.1f} GB")
    
    elif device.type == 'mps':
        print("Apple Silicon GPU 加速已启用")
        print("注意: MPS 不支持所有 CUDA 操作")
    
    elif device.type == 'cpu':
        print("⚠️  使用 CPU 训练会比较慢")
        print("如果您有 GPU,请安装对应的 PyTorch 版本:")
        print("  - NVIDIA GPU: https://pytorch.org/get-started/locally/")
        print("  - Apple Silicon: PyTorch 2.0+")
    
    print("=" * 60)


def get_device_config(device):
    """
    根据设备类型返回推荐配置
    
    Args:
        device: torch.device对象
        
    Returns:
        dict: 推荐的配置参数
    """
    config = {}
    
    if device.type == 'cuda':
        # CUDA 设备的推荐配置
        config['pin_memory'] = True
        config['num_workers'] = 4
        config['batch_size_multiplier'] = 1.0
        
    elif device.type == 'mps':
        # MPS 设备的推荐配置
        config['pin_memory'] = False  # MPS 不支持 pin_memory
        config['num_workers'] = 0     # MPS 在多进程时可能不稳定
        config['batch_size_multiplier'] = 0.8  # MPS 可能需要更小的 batch
        
    else:  # CPU
        # CPU 设备的推荐配置
        config['pin_memory'] = False
        config['num_workers'] = 0
        config['batch_size_multiplier'] = 0.5  # CPU 建议使用更小的 batch
    
    return config


def check_all_devices():
    """
    检查所有可用设备并打印信息
    
    Returns:
        list: 可用设备列表
    """
    available_devices = []
    
    print("=" * 60)
    print("检查可用设备...")
    print("=" * 60)
    
    # 检查 CUDA
    if torch.cuda.is_available():
        available_devices.append('cuda')
        print(f"✓ CUDA 可用")
        print(f"  版本: {torch.version.cuda}")
        print(f"  设备数: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("✗ CUDA 不可用")
    
    # 检查 MPS
    if hasattr(torch.backends, 'mps'):
        if torch.backends.mps.is_available():
            available_devices.append('mps')
            print(f"✓ MPS (Apple Silicon) 可用")
        else:
            print("✗ MPS 不可用")
    else:
        print("✗ MPS 不支持 (需要 PyTorch 2.0+)")
    
    # CPU 总是可用
    available_devices.append('cpu')
    print(f"✓ CPU 可用")
    
    print("=" * 60)
    print(f"可用设备: {', '.join(available_devices)}")
    print("=" * 60)
    
    return available_devices


if __name__ == "__main__":
    """测试设备检测"""
    print("设备检测测试\n")
    
    # 检查所有设备
    check_all_devices()
    
    # 获取最佳设备
    print("\n自动选择最佳设备:")
    device, device_name = get_device()
    print_device_info(device, device_name)
    
    # 获取设备配置
    print("\n设备推荐配置:")
    config = get_device_config(device)
    for key, value in config.items():
        print(f"  {key}: {value}")