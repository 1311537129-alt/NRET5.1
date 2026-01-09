"""数据划分模块"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from typing import List, Tuple, Dict


def partition_data_non_iid(dataset, num_clients: int, alpha: float = 0.5, 
                           seed: int = 42, min_samples: int = 100) -> Tuple[List[Subset], Dict]:
    """
    使用Dirichlet分布进行Non-IID数据划分
    
    Args:
        dataset: PyTorch数据集
        num_clients: 客户端数量
        alpha: Dirichlet分布参数 (越小越Non-IID)
        seed: 随机种子
        min_samples: 每个客户端最少样本数
    
    Returns:
        client_datasets: 每个客户端的数据子集列表
        partition_info: 划分信息
    """
    np.random.seed(seed)
    labels = np.array(dataset.targets)
    n_samples = len(labels)
    n_classes = len(np.unique(labels))
    
    client_idcs = [[] for _ in range(num_clients)]
    
    # 对每个类别进行划分
    for k in range(n_classes):
        idx_k = np.where(labels == k)[0]
        np.random.shuffle(idx_k)
        
        # 使用Dirichlet分布生成比例
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        
        # 限制每个客户端的数据量
        proportions = np.array([
            p * (len(idx_j) < n_samples / num_clients * 1.5) 
            for p, idx_j in zip(proportions, client_idcs)
        ])
        
        # 归一化
        if proportions.sum() > 0:
            proportions = proportions / proportions.sum()
        else:
            proportions = np.ones(num_clients) / num_clients
        
        # 计算累积和并划分
        cumsum = (np.cumsum(proportions) * len(idx_k)).astype(int)
        cumsum = np.insert(cumsum, 0, 0)
        
        for i in range(num_clients):
            client_idcs[i].extend(idx_k[cumsum[i]:cumsum[i + 1]].tolist())
    
    # 创建子集
    client_datasets = [Subset(dataset, idcs) for idcs in client_idcs]
    
    # 计算划分信息
    partition_info = {
        'num_clients': num_clients,
        'alpha': alpha,
        'samples_per_client': [len(idcs) for idcs in client_idcs],
        'class_distribution': [
            np.bincount(labels[idcs], minlength=n_classes).tolist() 
            for idcs in client_idcs
        ]
    }
    
    return client_datasets, partition_info


def get_cifar10_dataloaders(num_clients: int, alpha: float = 1.0, 
                            batch_size: int = 64, seed: int = 42,
                            data_dir: str = './data', 
                            augmentation: bool = True) -> Tuple[List[Subset], DataLoader]:
    """
    获取CIFAR-10数据集的客户端数据和测试加载器
    
    Args:
        num_clients: 客户端数量
        alpha: Dirichlet参数
        batch_size: 批次大小
        seed: 随机种子
        data_dir: 数据目录
        augmentation: 是否使用数据增强
    
    Returns:
        client_datasets: 客户端数据集列表
        test_loader: 测试数据加载器
    """
    # 训练数据变换
    if augmentation:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    
    # 测试数据变换
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    # 加载数据集
    train_dataset = torchvision.datasets.CIFAR10(
        data_dir, train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        data_dir, train=False, download=True, transform=test_transform
    )
    
    # 划分训练数据
    client_datasets, _ = partition_data_non_iid(train_dataset, num_clients, alpha, seed)
    
    # 创建测试加载器
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return client_datasets, test_loader
