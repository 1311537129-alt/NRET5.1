"""自适应阈值管理模块"""
import numpy as np
from typing import Dict, List, Optional
import copy


class AdaptiveThresholdManager:
    """
    自适应阈值管理器
    使用EMA (指数移动平均) 动态调整检测阈值
    """
    
    def __init__(self, ema_alpha: float = 0.3, num_std: float = 2.0):
        """
        Args:
            ema_alpha: EMA平滑系数
            num_std: 标准差倍数 (用于阈值计算)
        """
        self.ema_alpha = ema_alpha
        self.num_std = num_std
        
        # 绝对最小阈值 (防止过于宽松)
        self.abs_min = {
            'growth_lower': 1e-7,
            'update_norm_lower': 1e-5,
            'h_weighted_lower': 0.1
        }
        
        # 基线统计量
        self.baseline = {
            k: {'mean': 0.0, 'std': 0.0, 'count': 0}
            for k in ['growth', 'h_weighted', 'te', 'update_norm']
        }
        
        self.thresholds = {}
        self.initialized = False
    
    def initialize_from_warmup(self, results: List[Dict], num_std: Optional[float] = None) -> Dict:
        """
        从warmup阶段的结果初始化阈值
        
        Args:
            results: warmup阶段的客户端结果列表
            num_std: 覆盖默认标准差倍数
        
        Returns:
            初始化后的阈值字典
        """
        if num_std is not None:
            self.num_std = num_std
        
        stats = self._compute_stats(results)
        
        for k in ['growth', 'h_weighted', 'te', 'update_norm']:
            self.baseline[k] = {
                'mean': stats[k]['mean'],
                'std': stats[k]['std'],
                'count': len(results)
            }
        
        self._update_thresholds()
        self.initialized = True
        
        return self.thresholds
    
    def update_adaptive(self, results: List[Dict], round_num: int = 0):
        """
        自适应更新阈值 (使用EMA)
        
        Args:
            results: 当前轮次的有效客户端结果
            round_num: 当前轮次号
        """
        if not results or not self.initialized:
            return
        
        stats = self._compute_stats(results)
        
        for k in ['growth', 'h_weighted', 'te', 'update_norm']:
            # EMA更新
            self.baseline[k]['mean'] = (
                self.ema_alpha * stats[k]['mean'] + 
                (1 - self.ema_alpha) * self.baseline[k]['mean']
            )
            self.baseline[k]['std'] = (
                self.ema_alpha * stats[k]['std'] + 
                (1 - self.ema_alpha) * self.baseline[k]['std']
            )
        
        self._update_thresholds()
    
    def _compute_stats(self, results: List[Dict]) -> Dict:
        """计算统计量"""
        growth_vals, h_weighted_vals, te_vals, norm_vals = [], [], [], []
        
        for r in results:
            nret_seq = r.get('nret_seq', [])
            if not nret_seq:
                continue
            
            h_vals = [n['h_weighted'] for n in nret_seq]
            growth = np.mean(np.diff(h_vals)) if len(h_vals) > 1 else 0.0
            
            growth_vals.append(growth)
            h_weighted_vals.append(np.mean(h_vals))
            te_vals.append(np.mean([n['te'] for n in nret_seq]))
            norm_vals.append(np.linalg.norm(r.get('update', np.zeros(1))))
        
        return {
            'growth': {'mean': np.mean(growth_vals) if growth_vals else 0.0, 
                      'std': np.std(growth_vals) if growth_vals else 1.0},
            'h_weighted': {'mean': np.mean(h_weighted_vals) if h_weighted_vals else 0.0,
                          'std': np.std(h_weighted_vals) if h_weighted_vals else 1.0},
            'te': {'mean': np.mean(te_vals) if te_vals else 0.0,
                   'std': np.std(te_vals) if te_vals else 1.0},
            'update_norm': {'mean': np.mean(norm_vals) if norm_vals else 0.0,
                           'std': np.std(norm_vals) if norm_vals else 1.0}
        }
    
    def _update_thresholds(self):
        """根据基线更新阈值"""
        ns = self.num_std
        
        self.thresholds = {
            'growth_lower': max(
                self.baseline['growth']['mean'] - ns * self.baseline['growth']['std'],
                self.abs_min['growth_lower']
            ),
            'growth_upper': self.baseline['growth']['mean'] + ns * self.baseline['growth']['std'],
            'h_weighted_lower': max(
                self.baseline['h_weighted']['mean'] - ns * self.baseline['h_weighted']['std'],
                self.abs_min['h_weighted_lower']
            ),
            'h_weighted_upper': self.baseline['h_weighted']['mean'] + ns * self.baseline['h_weighted']['std'],
            'update_norm_lower': max(
                self.baseline['update_norm']['mean'] - ns * self.baseline['update_norm']['std'],
                self.abs_min['update_norm_lower']
            ),
            'update_norm_upper': self.baseline['update_norm']['mean'] + ns * self.baseline['update_norm']['std'],
        }
    
    def get_phase(self, round_num: int, total_rounds: int) -> str:
        """
        获取当前训练阶段
        
        Returns:
            'early' (前20%), 'normal' (中间60%), 'late' (后20%)
        """
        progress = round_num / total_rounds
        if progress < 0.2:
            return 'early'
        elif progress > 0.8:
            return 'late'
        else:
            return 'normal'
    
    def get_baseline_copy(self) -> Dict:
        """获取基线的深拷贝"""
        return copy.deepcopy(self.baseline)
