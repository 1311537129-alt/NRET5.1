"""模型基础工具"""
import torch
import torch.nn as nn
from collections import OrderedDict


def replace_bn_with_gn(module: nn.Module, num_groups: int = 32):
    """将BatchNorm替换为GroupNorm (适用于联邦学习)"""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_channels = child.num_features
            groups = num_groups if num_channels % num_groups == 0 else num_channels
            gn = nn.GroupNorm(groups, num_channels)
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, num_groups)


class ModelParamInfo:
    """模型参数信息管理器"""
    
    def __init__(self, model: nn.Module):
        self.param_info = OrderedDict()
        idx = 0
        for name, param in model.named_parameters():
            size = param.numel()
            self.param_info[name] = {'start': idx, 'end': idx + size, 'shape': param.shape}
            idx += size
        self.total_params = idx
        
        # 获取输出层名称
        self.output_layer_name = getattr(model, 'output_layer_name', None)
        self._compute_output_indices()
    
    def _compute_output_indices(self):
        """计算输出层参数索引"""
        self.output_indices = None
        if self.output_layer_name:
            start, end = None, None
            for name, info in self.param_info.items():
                if name.startswith(self.output_layer_name):
                    if start is None:
                        start = info['start']
                    end = info['end']
            if start is not None:
                self.output_indices = (start, end)
    
    def get_output_params(self, flat_params):
        """获取输出层参数"""
        if self.output_indices is not None:
            return flat_params[self.output_indices[0]:self.output_indices[1]]
        return flat_params[-1290:]  # 默认最后1290个参数


def get_model(model_name: str, num_classes: int = 10):
    """根据名称获取模型"""
    from .resnet import ResNet18_CIFAR
    from .simple_cnn import SimpleCNN
    
    models = {
        'resnet18': ResNet18_CIFAR,
        'simplecnn': SimpleCNN,
    }
    
    model_class = models.get(model_name.lower())
    if model_class is None:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    
    return model_class(num_classes=num_classes)
