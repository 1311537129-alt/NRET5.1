"""
模型模块
========
提供联邦学习框架中使用的模型架构

支持的模型:
- ResNet18 (CIFAR-10 适配版)
- SimpleCNN
- ConvNeXt V2 (通过 timm 库)
"""
from .resnet import ResNet18_CIFAR
from .simple_cnn import SimpleCNN
from .base import ModelParamInfo, replace_bn_with_gn
from .factory import get_model, get_model_class, get_convnextv2, get_model_info

__all__ = [
    # 模型类
    'ResNet18_CIFAR', 
    'SimpleCNN',
    # 工厂函数
    'get_model',
    'get_model_class', 
    'get_convnextv2',
    'get_model_info',
    # 工具函数
    'ModelParamInfo', 
    'replace_bn_with_gn',
]
