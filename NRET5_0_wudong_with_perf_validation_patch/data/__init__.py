"""
数据模块
========
提供联邦学习框架中使用的数据集和划分方法

支持的数据集:
- CIFAR-10
- Sleep-EDF (EEG)
"""
from .partition import partition_data_non_iid, get_cifar10_dataloaders
from .sleep_data import (
    SleepEDFDataset, 
    get_sleep_edf_dataloaders, 
    partition_sleep_data_non_iid,
    create_mock_sleep_edf_data
)

__all__ = [
    # CIFAR-10
    'partition_data_non_iid', 
    'get_cifar10_dataloaders',
    # Sleep-EDF
    'SleepEDFDataset',
    'get_sleep_edf_dataloaders',
    'partition_sleep_data_non_iid',
    'create_mock_sleep_edf_data',
]
