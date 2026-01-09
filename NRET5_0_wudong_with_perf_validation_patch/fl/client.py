"""联邦学习客户端模块 (v4.8 - 分层指纹)"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import copy
from typing import Dict, List, Optional, Tuple

# === [修复] 绝对导入 ===
from models.base import ModelParamInfo
from attacks.backdoor import BackdoorAttack
from attacks.lazy_attacks import get_lazy_attack, LazyAttack
from defense.nret import generate_nret, compute_fingerprint
from utils.dp import DifferentialPrivacy


# ==================== 分层指纹辅助函数 ====================

def split_params_by_layer(model, head_patterns: List[str] = None) -> Dict[str, List[str]]:
    """将模型参数分为 Body 和 Head 两组"""
    if head_patterns is None:
        head_patterns = ['classifier', 'head', 'fc', 'output', 'out', 'linear']
    
    param_names = [name for name, _ in model.named_parameters()]
    
    body_params = []
    head_params = []
    
    for name in param_names:
        name_lower = name.lower()
        is_head = any(pattern in name_lower for pattern in head_patterns)
        
        if is_head:
            head_params.append(name)
        else:
            body_params.append(name)
    
    # 备用策略：如果没有匹配到 Head，使用最后 2 个参数
    if not head_params and len(param_names) >= 2:
        head_params = param_names[-2:]
        body_params = param_names[:-2]
    
    return {'body': body_params, 'head': head_params}


def get_param_indices(model, param_groups: Dict[str, List[str]]) -> Dict[str, Tuple[int, int]]:
    """获取每组参数在展平向量中的起止索引"""
    indices = {}
    
    name_to_range = {}
    current_idx = 0
    for name, param in model.named_parameters():
        size = param.numel()
        name_to_range[name] = (current_idx, current_idx + size)
        current_idx += size
    
    for group_name, param_names in param_groups.items():
        if not param_names:
            indices[group_name] = (0, 0)
            continue
        
        starts = [name_to_range[n][0] for n in param_names if n in name_to_range]
        ends = [name_to_range[n][1] for n in param_names if n in name_to_range]
        
        if starts and ends:
            indices[group_name] = (min(starts), max(ends))
        else:
            indices[group_name] = (0, 0)
    
    return indices


def compute_layerwise_entropy(update: np.ndarray, start: int, end: int, 
                               num_bins: int = 10, laplace_eps: float = 1e-6) -> np.ndarray:
    """
    计算单组的熵指纹（带 Laplace 平滑）
    """
    if start >= end:
        return np.zeros(num_bins)
    
    group_update = update[start:end]
    abs_update = np.abs(group_update)
    
    if abs_update.max() < 1e-10:
        return np.zeros(num_bins)
    
    # 组内归一化
    std = np.std(abs_update) + 1e-10
    normalized = abs_update / std
    
    # 直方图 + Laplace 平滑
    hist, _ = np.histogram(normalized, bins=num_bins, range=(0, 5))
    hist = hist.astype(np.float64) + laplace_eps
    prob = hist / hist.sum()
    
    return prob


class FLClient:
    """
    联邦学习客户端 (v4.8)
    支持分层 NRET 指纹
    """
    
    def __init__(self, client_id: int, dataset, model_class,
                 device: str = 'cuda', batch_size: int = 64,
                 dp_epsilon: float = 5.0, dp_sensitivity: float = 0.1,
                 trigger_size: int = 3, target_label: int = 0,
                 num_classes: int = 10,
                 input_shape: Tuple[int, int, int] = (3, 32, 32),
                 enable_layerwise: bool = True):  # [v4.8] 新增
        """
        Args:
            enable_layerwise: 是否启用分层指纹
        """
        self.client_id = client_id
        self.dataset = dataset
        self.device = device
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.enable_layerwise = enable_layerwise
        
        # 模型
        self.model = self._create_model(model_class, num_classes, input_shape)
        self.model_class = model_class
        self.param_info = ModelParamInfo(self.model)
        
        # [v4.8] 分层指纹配置
        if enable_layerwise:
            self.param_groups = split_params_by_layer(self.model)
            self.param_indices = get_param_indices(self.model, self.param_groups)
            
            # 仅在第一个客户端打印
            if client_id == 0:
                n_body = self.param_indices['body'][1] - self.param_indices['body'][0]
                n_head = self.param_indices['head'][1] - self.param_indices['head'][0]
                print(f"  [LayerwiseFP] Body: {n_body:,} params, Head: {n_head:,} params")
                print(f"  [LayerwiseFP] Head layers: {self.param_groups['head']}")
        
        # 数据加载器
        self.trainloader = DataLoader(dataset, batch_size=batch_size, 
                                       shuffle=True, num_workers=0)
        
        # 差分隐私
        self.dp_epsilon = dp_epsilon
        self.dp_sensitivity = dp_sensitivity
        
        # 后门攻击
        self.backdoor_attack = BackdoorAttack(trigger_size, target_label)
        
        # 偷懒攻击缓存
        self.lazy_attack: Optional[LazyAttack] = None
        self.lazy_attack_type: Optional[str] = None
        self.lazy_attack_kwargs: Dict = {}
        self.prev_update: Optional[np.ndarray] = None
        self.prev_global_weights: Optional[dict] = None
        self.honest_norm_estimate: Optional[float] = None
    
    def _create_model(self, model_class, num_classes: int, 
                      input_shape: Tuple[int, int, int]):
        """创建模型"""
        try:
            model = model_class(num_classes=num_classes, input_shape=input_shape)
        except TypeError:
            model = model_class(num_classes=num_classes)
        
        return model.to(self.device)
    
    def set_lazy_attack(self, attack_type: str, **kwargs):
        """设置偷懒攻击类型"""
        self.lazy_attack_kwargs = kwargs.copy()
        
        if 'deceptive' in attack_type.lower():
            kwargs['dataloader'] = self.trainloader
        
        self.lazy_attack = get_lazy_attack(attack_type, **kwargs)
        self.lazy_attack_type = attack_type.lower()
    
    def update_honest_stats(self, honest_norm: float):
        """更新诚实节点统计量"""
        if self.honest_norm_estimate is None:
            self.honest_norm_estimate = honest_norm
        else:
            self.honest_norm_estimate = 0.3 * honest_norm + 0.7 * self.honest_norm_estimate
        
        if hasattr(self.lazy_attack, 'update_honest_stats'):
            self.lazy_attack.update_honest_stats(honest_norm)
    
    def _normal_training(self, global_weights: dict, epochs: int, lr: float = 0.01,
                        momentum: float = 0.9, is_backdoor: bool = False,
                        poison_rate: float = 0.3) -> Tuple[List[np.ndarray], List[float]]:
        """正常训练流程"""
        self.model.load_state_dict(global_weights)
        self.model.train()
        
        initial = torch.cat([p.data.clone().view(-1) 
                            for p in self.model.parameters()]).cpu().numpy()
        
        optimizer = optim.SGD(self.model.parameters(), lr=lr, 
                             momentum=momentum, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        updates_seq, losses = [], []
        
        for _ in range(epochs):
            running_loss, n_batch = 0.0, 0
            
            for x, y in self.trainloader:
                x, y = x.to(self.device), y.to(self.device)
                
                if is_backdoor:
                    x, y = self.backdoor_attack.poison_batch(x, y, poison_rate)
                
                optimizer.zero_grad()
                loss = criterion(self.model(x), y)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                n_batch += 1
            
            current = torch.cat([p.data.clone().view(-1) 
                               for p in self.model.parameters()]).cpu().numpy()
            updates_seq.append(current - initial)
            losses.append(running_loss / max(n_batch, 1))
        
        return updates_seq, losses
    
    def _compute_layerwise_fingerprints(self, update: np.ndarray) -> Dict[str, np.ndarray]:
        """
        [v4.8] 计算分层指纹
        """
        fingerprints = {}
        
        for group_name, (start, end) in self.param_indices.items():
            fingerprints[group_name] = compute_layerwise_entropy(
                update, start, end, num_bins=10, laplace_eps=1e-6
            )
        
        return fingerprints
    
    def local_training(self, global_weights: dict, epochs: int = 5, lr: float = 0.01,
                      momentum: float = 0.9, is_malicious: bool = False,
                      lazy_type: Optional[str] = None, poison_rate: float = 0.3) -> Dict:
        """本地训练主入口"""
        self.prev_global_weights = copy.deepcopy(global_weights)
        
        self.model.load_state_dict(global_weights)
        initial = torch.cat([p.data.clone().view(-1) 
                            for p in self.model.parameters()]).cpu().numpy()
        
        # === 攻击分支 ===
        if is_malicious and lazy_type:
            normalized_lazy_type = lazy_type.lower() if lazy_type else None
            if self.lazy_attack is None or self.lazy_attack_type != normalized_lazy_type:
                if not self.lazy_attack_kwargs:
                    if 'deceptive' in lazy_type.lower():
                        self.lazy_attack_kwargs = {
                            'forecaster_name': 'timesfm_200m',
                            'chunk_size': 64,
                            'use_mock': True
                        }
                self.set_lazy_attack(lazy_type, **self.lazy_attack_kwargs)
            
            updates_seq = self.lazy_attack.generate_update(
                self.model, global_weights, self.trainloader, epochs, 
                device=self.device
            )
            losses = [2.30] * epochs
            
            if updates_seq:
                self.prev_update = updates_seq[-1].copy()
        else:
            is_backdoor = is_malicious and lazy_type is None
            updates_seq, losses = self._normal_training(
                global_weights, epochs, lr, momentum, is_backdoor, poison_rate
            )
            
            if not is_malicious and updates_seq:
                self.prev_update = updates_seq[-1].copy()
        
        # === 生成 NRET ===
        output_indices = self.param_info.output_indices
        nret_seq, hash_chain = generate_nret(updates_seq, output_indices)
        
        # === 计算原始指纹 ===
        raw_fingerprint = compute_fingerprint(nret_seq)
        noisy_fingerprint = DifferentialPrivacy.add_laplace_noise(
            raw_fingerprint, self.dp_epsilon, self.dp_sensitivity
        )
        
        # === [v4.8] 计算分层指纹 ===
        final_update = updates_seq[-1] if updates_seq else np.zeros_like(initial)
        
        layerwise_fp = {}
        if self.enable_layerwise:
            layerwise_fp = self._compute_layerwise_fingerprints(final_update)
        
        return {
            'client_id': self.client_id,
            'update': final_update,
            'fingerprint': noisy_fingerprint,
            'raw_fingerprint': raw_fingerprint,
            'nret_seq': nret_seq,
            'hash_chain': hash_chain,
            'final_loss': losses[-1] if losses else 2.30,
            'is_malicious': is_malicious,
            'lazy_type': lazy_type if is_malicious else None,
            'attack_type': lazy_type if (is_malicious and lazy_type) else ('backdoor' if is_malicious else None),
            'entropy_growth': raw_fingerprint[5] if len(raw_fingerprint) > 5 else 0.0,
            'avg_h': raw_fingerprint[0] if len(raw_fingerprint) > 0 else 0.0,
            'avg_te': raw_fingerprint[1] if len(raw_fingerprint) > 1 else 0.0,
            # [v4.8] 分层指纹
            'fingerprint_body': layerwise_fp.get('body', np.zeros(10)),
            'fingerprint_head': layerwise_fp.get('head', np.zeros(10)),
        }
