"""聚合方法模块"""
import numpy as np
from typing import List, Optional


class AggregationMethods:
    """联邦学习聚合方法集合"""
    
    @staticmethod
    def fedavg(updates: List[np.ndarray], weights: Optional[List[float]] = None) -> np.ndarray:
        """
        FedAvg: 加权平均聚合
        
        Args:
            updates: 客户端更新列表
            weights: 聚合权重 (默认均匀)
        
        Returns:
            聚合后的更新
        """
        if weights is None:
            return np.mean(updates, axis=0)
        
        weights = np.array(weights)
        weights = weights / np.sum(weights)  # 归一化
        return np.sum([w * u for w, u in zip(weights, updates)], axis=0)
    
    @staticmethod
    def coordinate_median(updates: List[np.ndarray]) -> np.ndarray:
        """
        坐标级中位数聚合 (Byzantine-robust)
        
        Args:
            updates: 客户端更新列表
        
        Returns:
            聚合后的更新
        """
        stacked = np.stack(updates, axis=0)
        return np.median(stacked, axis=0)
    
    @staticmethod
    def trimmed_mean(updates: List[np.ndarray], trim_ratio: float = 0.1) -> np.ndarray:
        """
        截断均值聚合
        
        Args:
            updates: 客户端更新列表
            trim_ratio: 截断比例 (两端各截断)
        
        Returns:
            聚合后的更新
        """
        stacked = np.stack(updates, axis=0)
        n = len(updates)
        trim_n = int(n * trim_ratio)
        
        if trim_n == 0:
            return np.mean(stacked, axis=0)
        
        # 对每个参数维度进行截断
        sorted_updates = np.sort(stacked, axis=0)
        trimmed = sorted_updates[trim_n:-trim_n] if trim_n > 0 else sorted_updates
        
        return np.mean(trimmed, axis=0)
    
    @staticmethod
    def krum(updates: List[np.ndarray], num_mal: int = 1, multi_krum: bool = False) -> np.ndarray:
        """
        Krum聚合 (Byzantine-robust)
        
        Args:
            updates: 客户端更新列表
            num_mal: 预估恶意节点数
            multi_krum: 是否使用Multi-Krum
        
        Returns:
            聚合后的更新
        """
        n = len(updates)
        
        # 计算距离矩阵
        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(updates[i] - updates[j])
                dist_matrix[i, j] = dist_matrix[j, i] = d
        
        # 计算Krum分数
        k = n - num_mal - 2
        if k < 1:
            k = 1
        
        scores = []
        for i in range(n):
            sorted_dists = np.sort(dist_matrix[i])
            score = np.sum(sorted_dists[1:k+1])  # 排除自己
            scores.append(score)
        
        if multi_krum:
            # Multi-Krum: 选择分数最低的 n-num_mal 个
            selected_indices = np.argsort(scores)[:n - num_mal]
            return np.mean([updates[i] for i in selected_indices], axis=0)
        else:
            # Krum: 选择分数最低的一个
            best_idx = np.argmin(scores)
            return updates[best_idx]
    
    @staticmethod
    def risk_aware(updates: List[np.ndarray], scores: np.ndarray, 
                   reasons: List[str], decay_factor: float = 6.0) -> np.ndarray:
        """
        风险感知聚合 (v4.2)
        根据异常分数动态调整权重
        
        Args:
            updates: 客户端更新列表
            scores: 异常分数
            reasons: 异常原因
            decay_factor: 衰减因子
        
        Returns:
            聚合后的更新
        """
        weights = []
        
        for i, (score, reason) in enumerate(zip(scores, reasons)):
            if score > 0.4:
                w = 0.01  # 高分直接归零
            elif 'minority_group' in reason or 'isolated' in reason:
                w = 0.05  # 聚类异常
            elif 'far_from_global_median' in reason:
                w = max(0.1, np.exp(-score * decay_factor * 1.5))
            else:
                w = np.exp(-score * decay_factor)
            
            weights.append(w)
        
        # 归一化
        total_w = sum(weights)
        if total_w > 0:
            weights = [w / total_w for w in weights]
        else:
            weights = [1.0 / len(updates)] * len(updates)
        
        return AggregationMethods.fedavg(updates, weights)
