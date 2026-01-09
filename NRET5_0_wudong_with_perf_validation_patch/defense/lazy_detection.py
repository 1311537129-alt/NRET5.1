"""偷懒攻击检测模块 (v4.4 - 降低误报)"""
import numpy as np
from typing import Dict, List, Optional


class LazyDetector:
    """
    偷懒攻击检测器
    基于NRET特征检测各种偷懒攻击
    
    v4.4 更新: 提高检测阈值，降低 Non-IID 数据上的误报率
    """
    
    def __init__(self, baseline_stats: Dict, thresholds: Dict):
        """
        Args:
            baseline_stats: 诚实节点的基线统计量
            thresholds: 检测阈值
        """
        self.baseline_stats = baseline_stats
        self.thresholds = thresholds
    
    def detect(self, results: List[Dict], phase: str = 'normal') -> Dict:
        """
        检测偷懒攻击
        
        Args:
            results: 客户端结果列表
            phase: 训练阶段 ('early', 'normal', 'late')
        
        Returns:
            检测结果字典
        """
        detection = {
            'noise_clients': [],
            'replay_clients': [],
            'partial_clients': [],
            'scores': {}
        }
        
        if not self.baseline_stats:
            return detection
        
        # [v4.4] 大幅提高 z-score 阈值，降低误报
        z_th = {
            'early': {'noise': 8.0, 'replay': 7.0},   # 原来是 6.0, 5.0
            'normal': {'noise': 7.0, 'replay': 6.0},  # 原来是 5.0, 4.0
            'late': {'noise': 6.5, 'replay': 7.0}     # 原来是 4.5, 5.0
        }.get(phase, {'noise': 7.0, 'replay': 6.0})
        
        for r in results:
            cid = r['client_id']
            nret_seq = r.get('nret_seq', [])
            
            if not nret_seq:
                continue
            
            # 计算特征
            h_vals = [n['h_weighted'] for n in nret_seq]
            te_vals = [n['te'] for n in nret_seq]
            
            avg_h = np.mean(h_vals)
            avg_te = np.mean(te_vals)
            te_var = np.var(te_vals)
            growth = np.mean(np.diff(h_vals)) if len(h_vals) > 1 else 0.0
            norm = np.linalg.norm(r.get('update', np.zeros(1)))
            
            score = 0.0
            attack_type = None
            
            # === 噪声/Plausible 检测 ===
            h_mean = self.baseline_stats['h_weighted']['mean']
            h_std = self.baseline_stats['h_weighted']['std'] + 1e-10
            h_z = (avg_h - h_mean) / h_std
            
            if h_z > z_th['noise']:
                score += 0.3  # [v4.4] 降低单项分数从 0.4 到 0.3
                attack_type = 'noise'
            
            # TE异常检测
            te_mean = self.baseline_stats['te']['mean']
            te_std = self.baseline_stats['te']['std'] + 1e-10
            te_z = (avg_te - te_mean) / te_std
            
            # [v4.4] 要求 te_var 更小，且 z-score 更高
            if abs(te_z) > z_th['noise'] and te_var < 1e-8:
                score += 0.25
                if attack_type is None:
                    attack_type = 'plausible'
            
            # === 重放检测 ===
            g_mean = self.baseline_stats['growth']['mean']
            g_std = self.baseline_stats['growth']['std'] + 1e-10
            g_z = (growth - g_mean) / g_std
            
            growth_lower = self.thresholds.get('growth_lower', 1e-7)
            # [v4.4] 更严格的重放检测条件
            if g_z < -z_th['replay'] and abs(growth) < growth_lower * 0.1:
                score += 0.25
                if attack_type is None:
                    attack_type = 'replay'
            
            # 范数异常检测
            n_mean = self.baseline_stats['update_norm']['mean']
            n_std = self.baseline_stats['update_norm']['std'] + 1e-10
            n_z = (norm - n_mean) / n_std
            
            norm_lower = self.thresholds.get('update_norm_lower', 1e-5)
            # [v4.4] 更严格的范数异常检测
            if n_z < -z_th['replay'] and norm < norm_lower * 0.1:
                score += 0.25
                if attack_type is None:
                    attack_type = 'replay'
            
            # === Partial 检测 ===
            # [v4.4] 提高阈值从 3.5 到 5.0
            if n_z < -5.0 and abs(h_z) < 5.0:
                score += 0.2
                if attack_type is None:
                    attack_type = 'partial'
            
            detection['scores'][cid] = {
                'score': score,
                'type': attack_type,
                'h_z': h_z,
                'te_z': te_z,
                'g_z': g_z,
                'n_z': n_z
            }
            
            # [v4.4] 提高分类阈值从 0.6 到 0.7
            if score > 0.7:
                if attack_type in ['noise', 'plausible']:
                    detection['noise_clients'].append(cid)
                elif attack_type == 'partial':
                    detection['partial_clients'].append(cid)
                else:
                    detection['replay_clients'].append(cid)
        
        return detection
