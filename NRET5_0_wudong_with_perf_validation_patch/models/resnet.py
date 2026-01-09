"""ResNet18 for CIFAR-10"""
import torch
import torch.nn as nn
import torchvision.models as models
from .base import replace_bn_with_gn


class ResNet18_CIFAR(nn.Module):
    """
    适用于CIFAR-10的ResNet18
    - 修改第一层卷积核大小
    - 移除maxpool
    - 使用GroupNorm替代BatchNorm
    """
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.resnet = models.resnet18(weights=None)
        
        # 修改第一层以适应CIFAR-10的32x32输入
        self.resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.resnet.maxpool = nn.Identity()
        
        # 修改全连接层
        self.resnet.fc = nn.Linear(512, num_classes)
        
        # 替换BatchNorm为GroupNorm
        replace_bn_with_gn(self.resnet)
    
    def forward(self, x):
        return self.resnet(x)
    
    @property
    def output_layer_name(self):
        return 'resnet.fc'
