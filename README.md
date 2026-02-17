# Denoising Diffusion Probabilistic Model (DDPM)

这是一个模块化的 DDPM 实现,基于 [Ho et al., 2020](https://arxiv.org/abs/2006.11239) 的论文。

## 项目结构

```
.
├── config.py           # 配置文件
├── auto_config.py      # 自动配置工具(根据数据集自动调整参数)
├── check_device.py     # 自动检测当前环境device类型的工具(和当前项目没有什么关系, 可以防止任何其他环境或项目中运行, 主要提供检查使用)
├── device_utils.py     # 设备检测工具(自动选择 CUDA/MPS/CPU)
├── utils.py            # 工具函数
├── schedule.py         # 噪声调度策略
├── modules.py          # 神经网络基础模块
├── attention.py        # 注意力机制
├── unet.py             # U-Net模型
├── diffusion.py        # 扩散过程
├── dataset.py          # 数据集处理
├── trainer.py          # 训练器
├── train.py            # 训练脚本
├── sample.py           # 采样脚本
├── test_setup.py       # 安装测试脚本
├── requirements.txt    # 依赖项
└── README.md           # 项目说明
```

## 安装

```bash
pip install -r requirements.txt
```

### 验证安装

运行测试脚本确认一切正常:

```bash
python test_setup.py
```

这将测试:
- ✓ 所有依赖包是否已安装
- ✓ CUDA/MPS 设备可用性
- ✓ 模型是否能正确创建
- ✓ 数据集是否能正确加载
- ✓ 自动配置是否正常工作

## 使用方法

### 1. 配置模型

编辑 `config.py` 文件来调整超参数:

```python
class DiffusionConfig:
    timesteps = 300          # 扩散步数
    beta_schedule = 'linear' # 噪声调度: 'linear', 'cosine', 'quadratic', 'sigmoid'

class ModelConfig:
    dim = 64                 # 基础维度
    dim_mults = (1, 2, 4, 8) # 多尺度倍数
    channels = 3             # 输入通道数

class TrainingConfig:
    batch_size = 128         # 批次大小
    epochs = 5               # 训练轮数
    learning_rate = 1e-3     # 学习率

class DataConfig:
    dataset_name = "fashion_mnist"  # 数据集
    image_size = 28                 # 图像大小
```

### 2. 训练模型

```bash
python train.py
```

训练过程会自动:
- 下载并加载数据集
- 创建模型和优化器
- 定期保存模型和生成样本
- 在 `./results` 目录保存结果

### 3. 生成样本

从训练好的模型生成图像:

```bash
# 基础采样
python sample.py --checkpoint ./results/model_5000.pt --num_samples 64

# 可视化扩散过程
python sample.py --checkpoint ./results/model_5000.pt --visualize_process
```

## 支持的数据集

| 数据集 | 通道数 | 原始大小 | 训练大小 | 说明 |
|--------|--------|----------|----------|------|
| MNIST | 1 (灰度) | 28x28 | 32x32 | 手写数字 |
| Fashion-MNIST | 1 (灰度) | 28x28 | 32x32 | 服装图像 |
| CIFAR-10 | 3 (RGB) | 32x32 | 32x32 | 自然图像 |
| CelebA | 3 (RGB) | 178x218 | 64x64 | 人脸图像 |

**注意**: 
- 代码会自动调整图像大小以适应模型架构
- MNIST 和 Fashion-MNIST 会从 28x28 resize 到 32x32,以便进行下采样
- 所有配置(通道数、图像大小、下采样层数)都会自动优化

## 模型架构

### U-Net 结构
- **编码器**: 多尺度下采样,包含 ResNet块和注意力层
- **瓶颈层**: 使用注意力机制的中间层
- **解码器**: 多尺度上采样,带跳跃连接
- **时间嵌入**: 正弦位置编码注入每个层

### 关键组件
- **ResNet块**: 带有组归一化和时间调制
- **注意力**: 标准注意力和线性注意力
- **位置编码**: 正弦编码表示时间步

## 扩散过程

### 前向过程 (加噪)
根据噪声调度逐步向图像添加高斯噪声:

```
q(x_t | x_{t-1}) = N(x_t; √(1-β_t)x_{t-1}, β_t I)
```

### 反向过程 (去噪)
神经网络学习预测添加的噪声,然后逐步去噪:

```
p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), Σ_θ(x_t, t))
```

### 训练目标
最小化预测噪声和真实噪声之间的均方误差:

```
L = E[||ε - ε_θ(x_t, t)||²]
```

## 噪声调度

支持多种 beta 调度策略:

1. **线性调度** (原始 DDPM)
   - β 从 β_start 线性增长到 β_end
   
2. **余弦调度** (Improved DDPM)
   - 更平滑的噪声添加曲线
   - 在实践中通常效果更好

3. **二次调度**
   - β 按二次函数增长

4. **Sigmoid 调度**
   - 使用 sigmoid 函数的调度

## 参数说明

### 模型参数
- `dim`: 基础通道维度
- `dim_mults`: 每个分辨率级别的通道倍数
- `channels`: 输入图像通道数 (1=灰度, 3=RGB)
- `resnet_block_groups`: ResNet 块中的组归一化组数

### 训练参数
- `timesteps`: 扩散步数 (通常 300-1000)
- `batch_size`: 批次大小
- `learning_rate`: 学习率
- `epochs`: 训练轮数

## 性能提示

1. **GPU 加速**: 确保使用 GPU 训练 (`device='cuda'`)
2. **批次大小**: 根据 GPU 内存调整 batch_size
3. **时间步数**: 更多步数 = 更好质量但更慢采样
4. **模型大小**: 调整 `dim` 和 `dim_mults` 来平衡质量和速度

## 参考文献

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (Ho et al., 2020)
- [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672) (Nichol & Dhariwal, 2021)
- [The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion) (HuggingFace)

## 许可证

MIT License

---

## 常见问题与故障排除

### 1. 图像尺寸下采样错误

**错误信息**: `Shape mismatch, can't divide axis of length 7 in chunks of 2`

**原因**: 图像尺寸不是 2 的幂次,无法进行多次下采样

**解决方案**: 
- 代码已自动将 MNIST/Fashion-MNIST 从 28x28 调整为 32x32
- 确保使用 `auto_config.py` 提供的图像尺寸
- 如需自定义数据集,图像大小应为 2 的幂次(32, 64, 128, 256)

### 2. 通道数不匹配错误

### 2. 通道数不匹配错误

**错误信息**: `expected input[128, 1, 28, 28] to have 3 channels, but got 1 channels instead`

**原因**: 数据集通道数与模型配置不匹配

**解决方案**: 
- 代码已自动检测数据集通道数,无需手动配置
- 如果仍有问题,检查 `config.py` 中的 `ModelConfig.channels` 是否正确:
  - MNIST/Fashion-MNIST: `channels = 1`
  - CIFAR-10/CelebA: `channels = 3`

### 3. MPS (Apple Silicon) 相关警告

**警告信息**: `'pin_memory' argument is set as true but not supported on MPS`

**解决方案**: 
- 已在 `dataset.py` 中设置 `pin_memory=False`
- MPS 设备暂不支持此功能,不影响训练

### 4. 内存不足错误

**错误信息**: `RuntimeError: CUDA out of memory`

**解决方案**:
- 减小 `TrainingConfig.batch_size` (如 128 → 64 → 32)
- 减小 `ModelConfig.dim` (如 64 → 32)
- 使用更少的下采样层 `dim_mults = (1, 2, 4)` 而不是 `(1, 2, 4, 8)`

### 5. CPU 训练太慢

**建议**:
- 使用 GPU 训练 (`device='cuda'` 或 `device='mps'`)
- 减少 `DiffusionConfig.timesteps` (如 300 → 200)
- 减少训练轮数进行快速测试

### 6. 数据集下载失败

**解决方案**:
- 检查网络连接
- 手动下载数据集到 `data_root` 目录
- 使用代理或镜像源

### 7. 生成图像质量差

**可能原因**:
- 训练不充分 → 增加训练轮数
- 时间步数太少 → 增加 `timesteps`
- 模型太小 → 增加 `dim` 和 `dim_mults`
- 学习率不当 → 调整 `learning_rate`

### 8. 采样脚本找不到模型

**错误**: `FileNotFoundError: model_xxx.pt not found`

**解决方案**:
- 确保使用正确的检查点路径
- 检查 `results_folder` 目录中是否有保存的模型
- 完成至少一次保存间隔的训练