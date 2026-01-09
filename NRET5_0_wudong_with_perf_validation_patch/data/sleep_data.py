"""
Sleep-EDF 数据集加载模块 (v4.6 修复版)
=====================================
修复点:
1. 修复 n_samples 参数不生效的 bug (total_samples 未定义)
2. 使用 torch.nn.functional.interpolate 替代 scipy.ndimage.zoom (提速 10x+)
3. 降低 STFT 参数以生成更小的原始谱图
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from scipy import signal
from typing import Tuple, List, Optional, Dict
import os


class SleepEDFDataset(Dataset):
    """
    Sleep-EDF 数据集
    将 1D EEG 信号转换为 2D STFT 频谱图
    """
    
    def __init__(self, 
                 signals: np.ndarray, 
                 labels: np.ndarray,
                 fs: int = 100,
                 output_size: Tuple[int, int] = (32, 32),
                 num_channels: int = 3,
                 transform=None):
        """
        Args:
            signals: EEG 信号数组 [N, signal_length]
            labels: 标签数组 [N]
            fs: 采样频率
            output_size: 输出谱图尺寸 (H, W)
            num_channels: 输出通道数 (1 或 3)
            transform: 数据增强变换
        """
        self.signals = signals
        self.targets = labels
        self.fs = fs
        self.output_size = output_size
        self.num_channels = num_channels
        self.transform = transform
        
        print(f"  [SleepEDF] Loaded {len(signals)} samples, "
              f"output_size={output_size}, channels={num_channels}")
    
    def __len__(self) -> int:
        return len(self.signals)
    
    def eeg_to_spectrogram(self, eeg_signal: np.ndarray) -> torch.Tensor:
        """
        将 1D EEG 信号转换为 2D STFT 频谱图 (优化版)
        
        Args:
            eeg_signal: 1D EEG 信号
        
        Returns:
            torch.Tensor: 形状为 [C, H, W] 的频谱图
        """
        # 1. STFT (CPU 计算，但参数优化后更快)
        # nperseg=64, noverlap=32 产生较小的原始谱图，更适合 32x32 目标
        _, _, Zxx = signal.stft(eeg_signal, fs=self.fs, nperseg=64, noverlap=32)
        spectrogram = 10 * np.log10(np.abs(Zxx) + 1e-10)
        
        # 2. 转为 Tensor (移除 scipy.zoom，改用 torch 处理)
        spectrogram = torch.from_numpy(spectrogram).float()
        
        # 3. 归一化到 [0, 1]
        spec_min, spec_max = spectrogram.min(), spectrogram.max()
        if spec_max - spec_min > 1e-8:
            spectrogram = (spectrogram - spec_min) / (spec_max - spec_min)
        else:
            spectrogram = torch.zeros_like(spectrogram)
        
        # 4. 增加维度以适配 interpolate [Batch, Channel, H, W]
        # input shape: [Freq, Time] -> [1, 1, Freq, Time]
        spectrogram = spectrogram.unsqueeze(0).unsqueeze(0)
        
        # 5. 高速 Resize (使用 torch.nn.functional.interpolate)
        spectrogram = torch.nn.functional.interpolate(
            spectrogram,
            size=self.output_size,
            mode='bilinear',
            align_corners=False
        )
        
        # 6. 去除多余维度 -> [1, H, W]
        spectrogram = spectrogram.squeeze(0)
        
        # 7. 扩展通道 (Fake RGB) -> [3, H, W]
        if self.num_channels == 3:
            spectrogram = spectrogram.repeat(3, 1, 1)
        
        return spectrogram
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """获取单个样本"""
        spec = self.eeg_to_spectrogram(self.signals[idx])
        # spec 已经是 Tensor，不需要 torch.from_numpy
        if self.transform:
            spec = self.transform(spec)
        return spec, int(self.targets[idx])


def load_sleep_edf_data(data_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    加载 Sleep-EDF 数据
    
    Args:
        data_path: 数据文件路径 (.npz)
    
    Returns:
        (signals, labels) 元组
    """
    if not os.path.exists(data_path):
        print(f"  [WARNING] Data file not found: {data_path}")
        print(f"  [WARNING] Generating mock data for testing...")
        return generate_mock_sleep_data()
    
    data = np.load(data_path)
    signals = data['signals'] if 'signals' in data else data['x']
    labels = data['labels'] if 'labels' in data else data['y']
    
    print(f"  [SleepEDF] Loaded from {data_path}")
    print(f"  [SleepEDF] Signals shape: {signals.shape}, Labels shape: {labels.shape}")
    
    return signals, labels


def generate_mock_sleep_data(n_samples: int = 5000, 
                             signal_length: int = 3000,
                             n_classes: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成模拟 Sleep-EDF 数据用于测试
    
    Args:
        n_samples: 样本数量
        signal_length: 信号长度
        n_classes: 类别数
    
    Returns:
        (signals, labels) 元组
    """
    print(f"  [MOCK] Generating {n_samples} mock EEG signals...")
    
    np.random.seed(42)
    signals = np.random.randn(n_samples, signal_length).astype(np.float32)
    
    # 为不同类别添加不同的频率特征
    for i in range(n_samples):
        label = i % n_classes
        freq = 5 + label * 3  # 不同类别有不同的主频
        t = np.linspace(0, signal_length / 100, signal_length)
        signals[i] += 0.5 * np.sin(2 * np.pi * freq * t)
    
    labels = np.array([i % n_classes for i in range(n_samples)])
    
    return signals, labels


def partition_data_dirichlet(labels: np.ndarray, 
                             num_clients: int, 
                             alpha: float,
                             seed: int = 42) -> List[List[int]]:
    """
    使用 Dirichlet 分布划分数据到各客户端 (Non-IID)
    
    Args:
        labels: 标签数组
        num_clients: 客户端数量
        alpha: Dirichlet 分布参数 (越小越 Non-IID)
        seed: 随机种子
    
    Returns:
        各客户端的样本索引列表
    """
    np.random.seed(seed)
    n_classes = len(np.unique(labels))
    
    # 按类别分组
    class_indices = [np.where(labels == c)[0] for c in range(n_classes)]
    
    # 为每个客户端分配数据
    client_indices = [[] for _ in range(num_clients)]
    
    for c in range(n_classes):
        indices = class_indices[c]
        np.random.shuffle(indices)
        
        # Dirichlet 分布决定每个客户端获得该类别的比例
        proportions = np.random.dirichlet([alpha] * num_clients)
        
        # 按比例分配
        proportions = (proportions * len(indices)).astype(int)
        proportions[-1] = len(indices) - proportions[:-1].sum()  # 修正舍入误差
        
        start = 0
        for client_id, count in enumerate(proportions):
            client_indices[client_id].extend(indices[start:start + count].tolist())
            start += count
    
    # 打乱每个客户端的数据顺序
    for client_id in range(num_clients):
        np.random.shuffle(client_indices[client_id])
    
    return client_indices


def get_sleep_edf_dataloaders(
    num_clients: int,
    data_path: str = 'data/sleep_edf.npz',
    alpha: float = 1.0,
    batch_size: int = 64,
    seed: int = 42,
    output_size: Tuple[int, int] = (32, 32),
    num_channels: int = 3,
    test_ratio: float = 0.2,
    n_samples: int = None  # [v4.6] 限制样本数量
) -> Tuple[List[Dataset], DataLoader, Dict]:
    """
    获取 Sleep-EDF 数据加载器
    
    Args:
        num_clients: 客户端数量
        data_path: 数据文件路径
        alpha: Dirichlet 分布参数
        batch_size: 批次大小
        seed: 随机种子
        output_size: 输出谱图尺寸
        num_channels: 输出通道数
        test_ratio: 测试集比例
        n_samples: [v4.6] 限制总样本数量，None 表示使用全部数据
    
    Returns:
        (client_datasets, testloader, info) 元组
    """
    # 1. 加载数据
    signals, labels = load_sleep_edf_data(data_path)
    
    # [v4.6 修复] 先获取总样本数
    total_samples = len(signals)
    
    # [v4.6] 如果指定了 n_samples，只使用部分数据
    if n_samples is not None and n_samples < total_samples:
        np.random.seed(seed)
        sample_indices = np.random.choice(total_samples, n_samples, replace=False)
        signals = signals[sample_indices]
        labels = labels[sample_indices]
        print(f"  [SleepEDF] Subsampled: {n_samples}/{total_samples} ({n_samples/total_samples*100:.1f}%)")
    
    # 2. 划分训练集和测试集
    np.random.seed(seed)
    current_n_samples = len(signals)  # [修复] 使用不同的变量名避免冲突
    indices = np.random.permutation(current_n_samples)
    
    n_test = int(current_n_samples * test_ratio)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    train_signals = signals[train_indices]
    train_labels = labels[train_indices]
    test_signals = signals[test_indices]
    test_labels = labels[test_indices]
    
    print(f"  [SleepEDF] Train: {len(train_signals)}, Test: {len(test_signals)}")
    
    # 3. 创建完整的训练数据集
    full_train_dataset = SleepEDFDataset(
        train_signals, train_labels,
        output_size=output_size,
        num_channels=num_channels
    )
    
    # 4. 使用 Dirichlet 分布划分到各客户端
    client_indices = partition_data_dirichlet(
        train_labels, num_clients, alpha, seed
    )
    
    # 5. 创建各客户端的 Subset
    client_datasets = []
    for client_id in range(num_clients):
        subset = Subset(full_train_dataset, client_indices[client_id])
        client_datasets.append(subset)
        print(f"    Client {client_id}: {len(client_indices[client_id])} samples")
    
    # 6. 创建测试集
    test_dataset = SleepEDFDataset(
        test_signals, test_labels,
        output_size=output_size,
        num_channels=num_channels
    )
    testloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 7. 统计信息
    info = {
        'n_train': len(train_signals),
        'n_test': len(test_signals),
        'n_classes': len(np.unique(labels)),
        'client_sizes': [len(idx) for idx in client_indices]
    }
    
    return client_datasets, testloader, info


# ============================================================================
# 兼容性别名 (Backward Compatibility)
# ============================================================================

def partition_sleep_data_non_iid(signals, labels, num_clients, alpha=1.0, seed=42):
    """
    兼容性函数 - 使用 Dirichlet 分布划分数据
    
    这是 partition_data_dirichlet 的别名，保持向后兼容
    """
    return partition_data_dirichlet(labels, num_clients, alpha, seed)


def create_mock_sleep_edf_data(n_samples=5000, signal_length=3000, n_classes=5, save_path=None):
    """
    兼容性函数 - 创建模拟 Sleep-EDF 数据
    
    Args:
        n_samples: 样本数量
        signal_length: 信号长度
        n_classes: 类别数
        save_path: 保存路径（如果提供则保存为 .npz 文件）
    
    Returns:
        (signals, labels) 元组
    """
    signals, labels = generate_mock_sleep_data(n_samples, signal_length, n_classes)
    
    if save_path:
        np.savez(save_path, signals=signals, labels=labels)
        print(f"  [MOCK] Saved to {save_path}")
    
    return signals, labels


# 导出所有公开函数
__all__ = [
    'SleepEDFDataset',
    'load_sleep_edf_data',
    'generate_mock_sleep_data',
    'partition_data_dirichlet',
    'partition_sleep_data_non_iid',  # 兼容性别名
    'create_mock_sleep_edf_data',    # 兼容性别名
    'get_sleep_edf_dataloaders',
]
