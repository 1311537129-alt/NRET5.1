# Sleep-EDF + ConvNeXt V2 集成指南

本文档说明如何使用 `fl_defense_framework` 进行 Sleep-EDF EEG 数据的联邦学习训练。

## 新增功能

### 1. 数据集支持
- **CIFAR-10** (默认): 32x32 RGB 图像，10 类
- **Sleep-EDF**: EEG 信号 → STFT 谱图，5 类睡眠分期

### 2. 模型支持
- **ResNet18** (默认): 适配 CIFAR-10 的 ResNet18
- **SimpleCNN**: 简单卷积网络
- **ConvNeXt V2**: 通过 `timm` 库支持，推荐用于 Sleep-EDF

## 安装依赖

```bash
pip install -r requirements.txt
# 确保安装了 timm 库 (ConvNeXt V2 需要)
pip install timm>=0.9.0
```

## 使用方法

### 基本用法

```bash
# 运行 CIFAR-10 + ResNet18 (默认)
python -m fl_defense_framework.run --attack backdoor

# 运行 Sleep-EDF + ConvNeXt V2
python -m fl_defense_framework.run \
    --dataset sleep_edf \
    --model_name convnextv2 \
    --data_path /path/to/sleep_edf.npz \
    --attack backdoor
```

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset` | `cifar10` | 数据集: `cifar10`, `sleep_edf` |
| `--model_name` | `resnet18` | 模型: `resnet18`, `simplecnn`, `convnextv2` |
| `--data_path` | `""` | Sleep-EDF 数据文件路径 (.npz) |
| `--clients` | `10` | 客户端数量 |
| `--malicious` | `3` | 恶意客户端数量 |
| `--rounds` | `60` | 训练轮数 |
| `--attack` | `backdoor` | 攻击类型 |

### 数据格式 (Sleep-EDF)

Sleep-EDF 数据应为 `.npz` 格式：

```python
{
    'x': np.ndarray,  # shape: [N, 3000], EEG 信号 (30秒 * 100Hz)
    'y': np.ndarray,  # shape: [N], 类别标签 (0-4)
}
```

类别标签对应：
- 0: Wake (清醒)
- 1: N1 (睡眠1期)
- 2: N2 (睡眠2期)
- 3: N3 (深睡眠)
- 4: REM (快速眼动)

## 关键代码说明

### 1. STFT 谱图转换 (`data/sleep_data.py`)

```python
def eeg_to_spectrogram(self, eeg_signal: np.ndarray) -> np.ndarray:
    """
    将 1D EEG 信号转换为 2D 谱图
    
    处理流程:
    1. STFT 计算时频表示
    2. 取幅值 (magnitude)
    3. 转换为 dB 刻度
    4. Resize 到目标尺寸 (128x128)
    5. 归一化到 [0, 1]
    6. 复制到 3 通道 (RGB)
    """
    # Step 1: 短时傅里叶变换 (STFT)
    frequencies, times, Zxx = signal.stft(
        eeg_signal,
        fs=self.fs,           # 采样率 100Hz
        nperseg=self.nperseg,  # 窗口大小 256
        noverlap=self.noverlap, # 重叠 128
        window='hann'
    )
    
    # Step 2: 计算幅值谱
    magnitude = np.abs(Zxx)
    
    # Step 3: 转换为 dB 刻度
    spectrogram = 10 * np.log10(magnitude + 1e-10)
    
    # Step 4: Resize 到目标尺寸
    zoom_factors = (128 / spectrogram.shape[0], 128 / spectrogram.shape[1])
    spectrogram = zoom(spectrogram, zoom_factors, order=1)
    
    # Step 5: 归一化
    spectrogram = (spectrogram - spectrogram.min()) / (spectrogram.max() - spectrogram.min())
    
    # Step 6: 复制到 RGB 通道
    spectrogram = np.stack([spectrogram] * 3, axis=0)  # [3, 128, 128]
    
    return spectrogram.astype(np.float32)
```

### 2. 模型工厂 (`models/factory.py`)

```python
def get_model(name: str, num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """
    模型工厂函数
    
    Args:
        name: 'resnet18', 'simplecnn', 'convnextv2'
        num_classes: 输出类别数
        pretrained: 是否使用预训练权重
    """
    if name == 'resnet18':
        return ResNet18_CIFAR(num_classes=num_classes)
    elif name == 'simplecnn':
        return SimpleCNN(num_classes=num_classes)
    elif name == 'convnextv2':
        import timm
        return timm.create_model(
            'convnextv2_nano',
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=3,
        )
```

### 3. 配置自动适配 (`config/run.py`)

```python
def get_dataset_config(args):
    """根据数据集自动设置参数"""
    if args.dataset == 'sleep_edf':
        num_classes = 5
        input_shape = (3, 128, 128)  # STFT 谱图
    else:  # cifar10
        num_classes = 10
        input_shape = (3, 32, 32)
    return num_classes, input_shape
```

## 示例：完整训练流程

```bash
# 1. 准备 Sleep-EDF 数据
# 假设数据已预处理为 sleep_edf_train.npz

# 2. 运行训练 (5 个客户端，2 个恶意)
python -m fl_defense_framework.run \
    --dataset sleep_edf \
    --model_name convnextv2 \
    --data_path ./data/sleep_edf_train.npz \
    --clients 5 \
    --malicious 2 \
    --rounds 30 \
    --attack backdoor \
    --aggregation risk_aware

# 3. 如果没有数据，框架会自动创建模拟数据用于测试
python -m fl_defense_framework.run \
    --dataset sleep_edf \
    --model_name convnextv2 \
    --attack backdoor
```

## 文件结构

```
fl_defense_framework/
├── config/
│   ├── config.py      # 配置类 (新增 DatasetConfig, DATASET_PRESETS)
│   └── run.py         # 命令行入口 (新增 --dataset, --model_name)
├── data/
│   ├── partition.py   # CIFAR-10 划分
│   └── sleep_data.py  # Sleep-EDF 数据集 (STFT 转换)
├── models/
│   ├── factory.py     # 模型工厂 (新增 ConvNeXt V2)
│   ├── resnet.py      # ResNet18
│   └── simple_cnn.py  # SimpleCNN
├── experiments/
│   └── runner.py      # 实验运行器 (动态数据集/模型加载)
├── fl/
│   ├── client.py      # FL 客户端 (新增 num_classes 参数)
│   └── server.py      # FL 服务器 (新增 num_classes 参数)
└── requirements.txt   # 依赖 (新增 timm)
```

## 注意事项

1. **ConvNeXt V2 需要 timm 库**: `pip install timm>=0.9.0`
2. **输入尺寸**: Sleep-EDF 谱图默认 128x128，ConvNeXt V2 可以处理任意尺寸
3. **预训练权重**: ConvNeXt V2 默认使用 ImageNet 预训练，可通过 `pretrained=False` 关闭
4. **模拟数据**: 如果没有提供 `--data_path`，框架会自动创建模拟数据用于测试
