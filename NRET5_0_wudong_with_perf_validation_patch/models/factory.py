"""
模型工厂模块
============
提供统一的模型获取接口，支持:
- ResNet18 (CIFAR-10 适配版)
- SimpleCNN
- ConvNeXt V2 (通过 timm 库)
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple

from .base import replace_bn_with_gn


def get_model(
    name: str,
    num_classes: int = 10,
    pretrained: bool = True,
    input_channels: int = 3,
    input_size: Optional[Tuple[int, int]] = None,
) -> nn.Module:
    """
    模型工厂函数
    
    Args:
        name: 模型名称 ('resnet18', 'simplecnn', 'convnextv2')
        num_classes: 输出类别数
        pretrained: 是否使用预训练权重 (仅对 convnextv2 有效)
        input_channels: 输入通道数 (默认 3)
        input_size: 输入尺寸 (H, W)，用于某些模型的适配
    
    Returns:
        nn.Module: 实例化的模型
    
    Example:
        # CIFAR-10 + ResNet18
        model = get_model('resnet18', num_classes=10)
        
        # Sleep-EDF + ConvNeXt V2
        model = get_model('convnextv2', num_classes=5, pretrained=True)
    """
    name = name.lower()
    
    if name == 'resnet18':
        from .resnet import ResNet18_CIFAR
        return ResNet18_CIFAR(num_classes=num_classes)
    
    elif name == 'simplecnn':
        from .simple_cnn import SimpleCNN
        return SimpleCNN(num_classes=num_classes)
    
    elif name in ('convnextv2', 'convnext_v2', 'convnextv2_nano'):
        return get_convnextv2(
            num_classes=num_classes,
            pretrained=pretrained,
            input_channels=input_channels,
        )
    
    elif name.startswith('convnextv2_'):
        # 支持其他 ConvNeXt V2 变体: convnextv2_tiny, convnextv2_base, etc.
        variant = name  # e.g., 'convnextv2_tiny'
        return get_convnextv2(
            num_classes=num_classes,
            pretrained=pretrained,
            input_channels=input_channels,
            variant=variant,
        )
    
    else:
        available = ['resnet18', 'simplecnn', 'convnextv2', 'convnextv2_nano', 
                     'convnextv2_tiny', 'convnextv2_base']
        raise ValueError(f"Unknown model: {name}. Available: {available}")


def get_convnextv2(
    num_classes: int = 5,
    pretrained: bool = True,
    input_channels: int = 3,
    variant: str = 'convnextv2_nano',
) -> nn.Module:
    """
    获取 ConvNeXt V2 模型 (通过 timm 库)
    
    Args:
        num_classes: 输出类别数
        pretrained: 是否使用 ImageNet 预训练权重
        input_channels: 输入通道数
        variant: 模型变体 (默认 'convnextv2_nano')
            - convnextv2_nano: 最小版本，适合计算资源有限场景
            - convnextv2_tiny: 小型版本
            - convnextv2_base: 基础版本
            - convnextv2_large: 大型版本
    
    Returns:
        nn.Module: ConvNeXt V2 模型
    
    Note:
        - 需要安装 timm 库: pip install timm
        - 预训练模型基于 ImageNet-1K
        - 默认使用 nano 版本以平衡性能和效率
    """
    try:
        import timm
    except ImportError:
        raise ImportError(
            "timm library is required for ConvNeXt V2. "
            "Install it with: pip install timm"
        )
    
    # 创建模型
    # timm 的 ConvNeXt V2 模型名称格式: 'convnextv2_nano', 'convnextv2_tiny', etc.
    model = timm.create_model(
        variant,
        pretrained=pretrained,
        num_classes=num_classes,
        in_chans=input_channels,
    )
    
    # === [关键修复] 解冻所有参数，确保整个模型可训练 ===
    # timm 加载预训练权重时可能会冻结 backbone
    trainable_before = sum(p.requires_grad for p in model.parameters())
    total_params = sum(1 for _ in model.parameters())
    
    for param in model.parameters():
        param.requires_grad = True
    
    trainable_after = sum(p.requires_grad for p in model.parameters())
    
    if trainable_before != trainable_after:
        print(f"[MODEL] Unfroze parameters: {trainable_before} -> {trainable_after} / {total_params}")
    
    # 添加 output_layer_name 属性 (用于指纹提取等)
    model.output_layer_name = 'head.fc'  # ConvNeXt V2 的分类头
    
    print(f"[MODEL] Created {variant} with {num_classes} classes, "
          f"pretrained={pretrained}, in_channels={input_channels}")
    
    return model


def get_model_class(name: str):
    """
    获取模型类 (用于需要类而非实例的场景)
    
    Args:
        name: 模型名称
    
    Returns:
        模型类或包装类
    """
    name = name.lower()
    
    if name == 'resnet18':
        from .resnet import ResNet18_CIFAR
        return ResNet18_CIFAR
    
    elif name == 'simplecnn':
        from .simple_cnn import SimpleCNN
        return SimpleCNN
    
    elif name.startswith('convnextv2'):
        # 返回一个包装类，用于延迟创建
        class ConvNeXtV2Wrapper(nn.Module):
            """ConvNeXt V2 包装类，兼容现有代码的类实例化模式"""
            
            def __init__(self, num_classes: int = 5, **kwargs):
                super().__init__()
                variant = name if name != 'convnextv2' else 'convnextv2_nano'
                self.model = get_convnextv2(
                    num_classes=num_classes,
                    pretrained=kwargs.get('pretrained', True),
                    input_channels=kwargs.get('input_channels', 3),
                    variant=variant,
                )
                self.output_layer_name = self.model.output_layer_name
                
                # === [关键修复] 确保所有参数可训练 ===
                for param in self.model.parameters():
                    param.requires_grad = True
            
            def forward(self, x):
                return self.model(x)
            
            def parameters(self, recurse: bool = True):
                """确保返回内部模型的所有参数"""
                return self.model.parameters(recurse=recurse)
            
            def named_parameters(self, prefix: str = '', recurse: bool = True):
                """确保返回内部模型的所有命名参数"""
                return self.model.named_parameters(prefix=prefix, recurse=recurse)
            
            def state_dict(self, *args, **kwargs):
                """返回内部模型的 state_dict"""
                return self.model.state_dict(*args, **kwargs)
            
            def load_state_dict(self, state_dict, *args, **kwargs):
                """加载到内部模型"""
                return self.model.load_state_dict(state_dict, *args, **kwargs)
        
        return ConvNeXtV2Wrapper
    
    else:
        raise ValueError(f"Unknown model: {name}")


# ============================================================================
# 模型信息辅助函数
# ============================================================================

def get_model_info(name: str) -> dict:
    """
    获取模型基本信息
    
    Args:
        name: 模型名称
    
    Returns:
        包含模型信息的字典
    """
    info = {
        'resnet18': {
            'name': 'ResNet18 (CIFAR)',
            'params': '~11M',
            'input_size': (3, 32, 32),
            'recommended_datasets': ['cifar10', 'cifar100'],
        },
        'simplecnn': {
            'name': 'Simple CNN',
            'params': '~1M',
            'input_size': (3, 32, 32),
            'recommended_datasets': ['cifar10', 'mnist'],
        },
        'convnextv2': {
            'name': 'ConvNeXt V2 Nano',
            'params': '~15M',
            'input_size': (3, 224, 224),  # 默认，可 resize
            'recommended_datasets': ['sleep_edf', 'imagenet'],
        },
        'convnextv2_tiny': {
            'name': 'ConvNeXt V2 Tiny',
            'params': '~28M',
            'input_size': (3, 224, 224),
            'recommended_datasets': ['sleep_edf', 'imagenet'],
        },
    }
    
    return info.get(name.lower(), {'name': name, 'params': 'unknown'})


def count_parameters(model: nn.Module) -> int:
    """统计模型可训练参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    import torch
    
    print("=" * 60)
    print("Testing Model Factory")
    print("=" * 60)
    
    # Test 1: ResNet18
    print("\n[Test 1] ResNet18 for CIFAR-10")
    model = get_model('resnet18', num_classes=10)
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    print(f"  Input: {x.shape}, Output: {y.shape}")
    print(f"  Parameters: {count_parameters(model):,}")
    
    # Test 2: SimpleCNN
    print("\n[Test 2] SimpleCNN")
    model = get_model('simplecnn', num_classes=10)
    y = model(x)
    print(f"  Input: {x.shape}, Output: {y.shape}")
    print(f"  Parameters: {count_parameters(model):,}")
    
    # Test 3: ConvNeXt V2 for Sleep-EDF
    print("\n[Test 3] ConvNeXt V2 for Sleep-EDF")
    try:
        model = get_model('convnextv2', num_classes=5, pretrained=False)
        x = torch.randn(2, 3, 128, 128)  # Sleep-EDF spectrogram size
        y = model(x)
        print(f"  Input: {x.shape}, Output: {y.shape}")
        print(f"  Parameters: {count_parameters(model):,}")
    except ImportError as e:
        print(f"  Skipped: {e}")
    
    # Test 4: Model class for FL
    print("\n[Test 4] Model Class (for FL)")
    ModelClass = get_model_class('resnet18')
    model = ModelClass(num_classes=10)
    print(f"  Created via class: {type(model).__name__}")
    
    print("\n" + "=" * 60)
    print("All tests passed!")
