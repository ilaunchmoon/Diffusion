"""
测试安装和配置是否正确
"""

import torch
import sys

def test_imports():
    """测试所有必要的包是否已安装"""
    print("=" * 60)
    print("测试导入...")
    print("=" * 60)
    
    packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'einops': 'Einops',
        'matplotlib': 'Matplotlib',
        'tqdm': 'TQDM',
        'PIL': 'Pillow'
    }
    
    failed = []
    for package, name in packages.items():
        try:
            __import__(package)
            print(f"✓ {name} 已安装")
        except ImportError:
            print(f"✗ {name} 未安装")
            failed.append(name)
    
    if failed:
        print(f"\n缺少以下包: {', '.join(failed)}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    print("\n所有依赖包已正确安装!")
    return True


def test_cuda():
    """测试计算设备"""
    print("\n" + "=" * 60)
    print("测试计算设备...")
    print("=" * 60)
    
    from device_utils import check_all_devices, get_device, get_device_config
    
    # 检查所有设备
    available = check_all_devices()
    
    # 获取最佳设备
    device, device_name = get_device()
    print(f"\n✓ 自动选择设备: {device_name}")
    
    # 获取设备配置
    config = get_device_config(device)
    print(f"  设备推荐配置:")
    for key, value in config.items():
        print(f"    {key}: {value}")
    
    return True


def test_model_creation():
    """测试模型创建"""
    print("\n" + "=" * 60)
    print("测试模型创建...")
    print("=" * 60)
    
    try:
        from unet import Unet
        
        # 创建小型测试模型
        model = Unet(
            dim=32,
            dim_mults=(1, 2),
            channels=1,
            resnet_block_groups=4
        )
        
        num_params = sum(p.numel() for p in model.parameters())
        print(f"✓ 模型创建成功")
        print(f"  参数量: {num_params:,}")
        
        # 测试前向传播
        x = torch.randn(2, 1, 28, 28)
        t = torch.randint(0, 100, (2,))
        
        with torch.no_grad():
            output = model(x, t)
        
        print(f"✓ 前向传播测试通过")
        print(f"  输入形状: {x.shape}")
        print(f"  输出形状: {output.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ 模型测试失败: {e}")
        return False


def test_dataset():
    """测试数据集加载"""
    print("\n" + "=" * 60)
    print("测试数据集加载...")
    print("=" * 60)
    
    try:
        from dataset import get_dataloader
        
        print("尝试加载 Fashion-MNIST 数据集...")
        dataloader = get_dataloader(
            dataset_name='fashion_mnist',
            image_size=28,
            batch_size=4,
            data_root='./data'
        )
        
        # 获取一个批次
        batch = next(iter(dataloader))
        images = batch[0] if isinstance(batch, (list, tuple)) else batch
        
        print(f"✓ 数据集加载成功")
        print(f"  批次形状: {images.shape}")
        print(f"  数据范围: [{images.min():.2f}, {images.max():.2f}]")
        
        return True
        
    except Exception as e:
        print(f"✗ 数据集测试失败: {e}")
        print("  注意: 首次运行会下载数据集,需要网络连接")
        return False


def test_auto_config():
    """测试自动配置"""
    print("\n" + "=" * 60)
    print("测试自动配置...")
    print("=" * 60)
    
    try:
        from auto_config import auto_configure, get_dataset_info
        
        datasets = ['mnist', 'fashion_mnist', 'cifar10']
        
        for dataset in datasets:
            info = get_dataset_info(dataset)
            config = auto_configure(dataset)
            print(f"✓ {dataset}: {info['channels']}通道, {info['image_size']}x{info['image_size']}")
        
        return True
        
    except Exception as e:
        print(f"✗ 自动配置测试失败: {e}")
        return False


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("扩散模型安装测试")
    print("=" * 60)
    
    results = []
    
    # 运行测试
    results.append(("导入测试", test_imports()))
    test_cuda()  # 信息性测试,不影响结果
    results.append(("模型创建", test_model_creation()))
    results.append(("自动配置", test_auto_config()))
    results.append(("数据集加载", test_dataset()))
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{name}: {status}")
    
    all_passed = all(passed for _, passed in results)
    
    if all_passed:
        print("\n" + "=" * 60)
        print("✓ 所有测试通过!可以开始训练了")
        print("运行: python train.py")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("✗ 部分测试失败,请检查上述错误信息")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()