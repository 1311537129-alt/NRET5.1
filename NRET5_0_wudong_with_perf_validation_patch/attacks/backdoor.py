"""后门攻击模块"""
import torch
import torch.nn as nn
from typing import Tuple


class BackdoorAttack:
    """
    后门攻击实现
    通过在训练数据中注入带有触发器的样本来植入后门
    """
    
    def __init__(self, trigger_size: int = 3, target_label: int = 0):
        """
        Args:
            trigger_size: 触发器大小 (像素)
            target_label: 目标标签
        """
        self.trigger_size = trigger_size
        self.target_label = target_label
    
    def add_trigger(self, images: torch.Tensor) -> torch.Tensor:
        """
        在图像右下角添加白色方块触发器
        
        Args:
            images: 输入图像 [B, C, H, W]
        
        Returns:
            带触发器的图像
        """
        images = images.clone()
        images[:, :, -self.trigger_size:, -self.trigger_size:] = 1.0
        return images
    
    def poison_batch(self, images: torch.Tensor, labels: torch.Tensor, 
                     poison_rate: float = 0.3) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对一个批次进行投毒
        
        Args:
            images: 输入图像
            labels: 原始标签
            poison_rate: 投毒比例
        
        Returns:
            投毒后的图像和标签
        """
        images = images.clone()
        labels = labels.clone()
        
        batch_size = images.size(0)
        n_poison = int(batch_size * poison_rate)
        
        if n_poison > 0:
            # 随机选择要投毒的样本
            idx = torch.randperm(batch_size)[:n_poison]
            images[idx] = self.add_trigger(images[idx])
            labels[idx] = self.target_label
        
        return images, labels
    
    def evaluate_asr(self, model: nn.Module, dataloader, device: str = 'cuda') -> float:
        """
        评估攻击成功率 (ASR)
        
        Args:
            model: 目标模型
            dataloader: 测试数据加载器
            device: 计算设备
        
        Returns:
            攻击成功率
        """
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in dataloader:
                # 只测试非目标类别的样本
                mask = labels != self.target_label
                if mask.sum() == 0:
                    continue
                
                images = images[mask].to(device)
                
                # 添加触发器
                triggered_images = self.add_trigger(images)
                
                # 预测
                outputs = model(triggered_images)
                predictions = torch.argmax(outputs, dim=1)
                
                # 计算成功率
                correct += (predictions == self.target_label).sum().item()
                total += images.size(0)
        
        return correct / total if total > 0 else 0.0
