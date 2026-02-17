#!/usr/bin/env python3
"""
检查可用计算设备
快速查看系统上可用的 CUDA/MPS/CPU 设备

目的: 提供一个检查当前环境是什么设备的脚本, 和diffusion_model所有流程都没有什么关系, 可以防止任何其他环境或项目中运行
"""

import torch
import sys


def print_header(title):
    """打印标题"""
    print("\n" + "=" * 70)
    print(title.center(70))
    print("=" * 70)


def check_pytorch_version():
    """检查 PyTorch 版本"""
    print_header("PyTorch 版本信息")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"Python 版本: {sys.version.split()[0]}")


def check_cuda():
    """检查 CUDA 设备"""
    print_header("CUDA (NVIDIA GPU) 检测")
    
    if not torch.cuda.is_available():
        print("❌ CUDA 不可用")
        print("\n如果您有 NVIDIA GPU:")
        print("  1. 检查是否安装了 NVIDIA 驱动")
        print("  2. 安装 CUDA 版本的 PyTorch:")
        print("     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
        return False
    
    print("✅ CUDA 可用")
    print(f"\n基本信息:")
    print(f"  CUDA 版本: {torch.version.cuda}")
    print(f"  cuDNN 版本: {torch.backends.cudnn.version()}")
    print(f"  GPU 数量: {torch.cuda.device_count()}")
    
    print(f"\nGPU 详细信息:")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"\n  GPU {i}: {props.name}")
        print(f"    计算能力: {props.major}.{props.minor}")
        print(f"    总显存: {props.total_memory / 1024**3:.2f} GB")
        
        # 获取当前显存使用情况
        torch.cuda.set_device(i)
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        print(f"    已分配: {allocated:.2f} GB")
        print(f"    已保留: {reserved:.2f} GB")
        print(f"    可用: {(props.total_memory / 1024**3 - reserved):.2f} GB")
    
    # 性能测试
    print(f"\n性能快速测试:")
    try:
        device = torch.device('cuda:0')
        x = torch.randn(1000, 1000, device=device)
        
        # 预热
        for _ in range(10):
            y = torch.matmul(x, x)
        
        # 计时
        import time
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            y = torch.matmul(x, x)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        print(f"  矩阵乘法 (1000x1000, 100次): {elapsed*1000:.2f} ms")
        print(f"  性能评估: {'⚡⚡⚡ 优秀' if elapsed < 0.1 else '⚡⚡ 良好' if elapsed < 0.5 else '⚡ 一般'}")
    except Exception as e:
        print(f"  性能测试失败: {e}")
    
    return True


def check_mps():
    """检查 MPS 设备 (Apple Silicon)"""
    print_header("MPS (Apple Silicon) 检测")
    
    if not hasattr(torch.backends, 'mps'):
        print("❌ MPS 不支持")
        print("\nMPS 需要:")
        print("  - Apple Silicon Mac (M1/M2/M3)")
        print("  - PyTorch 2.0 或更高版本")
        print("  - macOS 12.3 或更高版本")
        return False
    
    if not torch.backends.mps.is_available():
        print("❌ MPS 不可用")
        print("\n可能的原因:")
        print("  - 不是 Apple Silicon Mac")
        print("  - PyTorch 版本过低 (需要 2.0+)")
        print("  - macOS 版本过低 (需要 12.3+)")
        return False
    
    print("✅ MPS 可用")
    print("\n设备信息:")
    print("  设备类型: Apple Silicon GPU")
    print("  后端: Metal Performance Shaders")
    
    # 性能测试
    print(f"\n性能快速测试:")
    try:
        device = torch.device('mps')
        x = torch.randn(1000, 1000, device=device)
        
        # 预热
        for _ in range(10):
            y = torch.matmul(x, x)
        
        # 计时
        import time
        start = time.time()
        for _ in range(100):
            y = torch.matmul(x, x)
        elapsed = time.time() - start
        
        print(f"  矩阵乘法 (1000x1000, 100次): {elapsed*1000:.2f} ms")
        print(f"  性能评估: {'⚡⚡ 良好' if elapsed < 0.5 else '⚡ 一般'}")
    except Exception as e:
        print(f"  性能测试失败: {e}")
    
    print("\n⚠️  MPS 限制:")
    print("  - 不支持 pin_memory")
    print("  - 部分操作可能回退到 CPU")
    print("  - 多进程数据加载可能不稳定")
    
    return True


def check_cpu():
    """检查 CPU 信息"""
    print_header("CPU 信息")
    
    print("✅ CPU 总是可用")
    
    import multiprocessing
    print(f"\nCPU 信息:")
    print(f"  逻辑核心数: {multiprocessing.cpu_count()}")
    
    # 性能测试
    print(f"\n性能快速测试:")
    try:
        device = torch.device('cpu')
        x = torch.randn(1000, 1000, device=device)
        
        import time
        start = time.time()
        for _ in range(100):
            y = torch.matmul(x, x)
        elapsed = time.time() - start
        
        print(f"  矩阵乘法 (1000x1000, 100次): {elapsed*1000:.2f} ms")
        print(f"  性能评估: {'⚡ 可用' if elapsed < 5 else '🐌 较慢'}")
    except Exception as e:
        print(f"  性能测试失败: {e}")
    
    print("\n⚠️  CPU 训练:")
    print("  - 速度较慢(比GPU慢10-100倍)")
    print("  - 建议使用较小的模型和批次大小")
    print("  - 适合快速测试和调试")


def recommend_device():
    """推荐设备配置"""
    print_header("设备推荐")
    
    has_cuda = torch.cuda.is_available()
    has_mps = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    
    if has_cuda:
        print("🎯 推荐使用: CUDA")
        print("   原因: NVIDIA GPU 提供最佳性能")
        print("   配置: device = None  # 自动选择 CUDA")
        
    elif has_mps:
        print("🎯 推荐使用: MPS")
        print("   原因: Apple Silicon GPU 提供良好性能")
        print("   配置: device = None  # 自动选择 MPS")
        print("\n   注意事项:")
        print("   - 某些操作可能比 CUDA 慢")
        print("   - 建议使用较小的 batch size")
        
    else:
        print("🎯 推荐使用: CPU")
        print("   原因: 没有检测到 GPU")
        print("   配置: device = None  # 自动选择 CPU")
        print("\n   性能优化建议:")
        print("   - 减小模型大小 (dim = 32)")
        print("   - 减小批次大小 (batch_size = 16-32)")
        print("   - 减少时间步数 (timesteps = 100-200)")
        print("   - 减少训练轮数进行测试")
    
    print("\n" + "=" * 70)
    print("自动设备检测已启用:")
    print("  代码会自动选择最佳设备,无需手动配置!")
    print("  优先级: CUDA > MPS > CPU")
    print("=" * 70)


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("扩散模型 - 设备检测工具".center(70))
    print("=" * 70)
    
    # 检查 PyTorch 版本
    check_pytorch_version()
    
    # 检查各种设备
    has_cuda = check_cuda()
    has_mps = check_mps()
    check_cpu()
    
    # 给出推荐
    recommend_device()
    
    # 汇总
    print_header("检测结果汇总")
    devices = []
    if has_cuda:
        devices.append("✅ CUDA")
    if has_mps:
        devices.append("✅ MPS")
    devices.append("✅ CPU")
    
    print("可用设备:", " | ".join(devices))
    
    if has_cuda or has_mps:
        print("\n状态: 🎉 GPU 可用,可以开始训练!")
    else:
        print("\n状态: ⚠️  仅 CPU 可用,训练会比较慢")
    
    print("\n下一步:")
    print("  1. 运行完整测试: python test_setup.py")
    print("  2. 开始训练: python train.py")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()