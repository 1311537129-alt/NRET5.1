"""
异常检测整合模块 (v5.1)
整合聚类检测、偷懒检测、时序检测的结果

v5.1 关键修复:
1. [优先级1.1] 有 trusted anchors 时，跳过全局 median 距离加分（避免 relativity trap）
2. [优先级1.2] 无 anchors 时，使用内聚度最强簇为良性（替代"最大簇优先"）
3. [新增] 历史一致性加分/减分项
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from .clustering import REFClustering


class AnomalyDetector:
    """
    异常检测器 (v5.1)
    整合多种检测方法的结果
    """
    
    def __init__(self, enable_temporal: bool = True, 
                 strict_mode: bool = True,
                 cluster_weight: float = 1.0,
                 history_window: int = 5):  # [v5.1] 新增历史窗口
        """
        Args:
            enable_temporal: 是否启用时序检测
            strict_mode: 严格模式（True = 正常检测，False = 宽松模式）
            cluster_weight: 聚类检测的权重 (1.0 = 正常, 0.5 = 降低)
            history_window: 历史一致性追踪窗口大小
        """
        self.enable_temporal = enable_temporal
        self.strict_mode = strict_mode
        self.cluster_weight = cluster_weight
        self.history_window = history_window
        
        self.client_risk: Dict[int, float] = {}
        self.blacklist: set = set()
        
        # [v5.1] 历史一致性追踪
        self.label_history: Dict[int, List[int]] = defaultdict(list)  # {cid: [labels]}
    
    def detect(self, cluster_result: Dict, lazy_det: Optional[Dict] = None,
               temporal_det: Optional[Dict] = None, phase: str = 'normal',
               fingerprints: Optional[np.ndarray] = None,
               trusted_client_ids: Optional[List[int]] = None) -> Dict:
        """
        综合检测异常
        
        Args:
            cluster_result: 聚类结果
            lazy_det: 偷懒检测结果
            temporal_det: 时序检测结果
            phase: 训练阶段
            fingerprints: 指纹矩阵 (用于全局中位数检测)
            trusted_client_ids: 可信锚点客户端 ID 列表
        
        Returns:
            检测结果字典
        """
        labels = cluster_result['labels']
        cids = cluster_result['client_ids']
        dists = cluster_result['distances_to_center']
        n = len(cids)
        
        scores = np.zeros(n)
        is_anomaly = np.zeros(n, dtype=bool)
        reasons = [''] * n
        
        # === 1. 确定良性簇 (v5.1 改进) ===
        unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
        
        if len(counts) > 0:
            max_cluster_size = np.max(counts)
            largest_label = unique_labels[np.argmax(counts)]
            
            # [v5.1] 可信锚点辅助：确定 trusted_label
            trusted_label = None
            use_trusted_anchor = False
            
            if trusted_client_ids and len(trusted_client_ids) >= 2:
                tset = set(trusted_client_ids)
                trusted_counts = {lab: 0 for lab in unique_labels}
                for i, cid in enumerate(cids):
                    lab = labels[i]
                    if lab in trusted_counts and cid in tset:
                        trusted_counts[lab] += 1
                
                best_lab = max(trusted_counts, key=trusted_counts.get) if trusted_counts else None
                # 只有当可信锚点足够集中时才启用
                if best_lab is not None:
                    best_cnt = trusted_counts.get(best_lab, 0)
                    if best_cnt >= max(2, int(0.6 * len(trusted_client_ids))):
                        trusted_label = best_lab
                        use_trusted_anchor = True
            
            # [v5.1 优先级1.2] 无 anchors 时，使用内聚度最强簇作为良性簇
            cohesion_scores = cluster_result.get('cohesion_scores', {})
            if not use_trusted_anchor and cohesion_scores:
                # 选择内聚度最高的簇作为良性簇
                best_cohesion_label = max(cohesion_scores, key=cohesion_scores.get)
                benign_label = best_cohesion_label
            elif use_trusted_anchor:
                benign_label = trusted_label
            else:
                benign_label = largest_label  # 最后回退：最大簇
            
            # 启用聚类检测门槛
            if use_trusted_anchor:
                enable_cluster_detection = True
            else:
                cluster_dominance = max_cluster_size / n
                enable_cluster_detection = cluster_dominance > 0.35  # [v5.1] 从 0.4 调整
            
            for i, label in enumerate(labels):
                cid = cids[i]
                
                # [v5.1] 更新历史
                self._update_label_history(cid, label)
                
                if label == -1:
                    # 孤立节点 - 高度可疑
                    scores[i] += 0.6 * self.cluster_weight
                    reasons[i] = 'cluster:isolated'
                    
                elif label >= 0 and enable_cluster_detection:
                    # [v5.1] 非良性簇判定（统一逻辑，不再区分 trusted/非trusted）
                    if label != benign_label:
                        label_idx = list(unique_labels).index(label)
                        current_count = counts[label_idx]
                        size_ratio = current_count / max_cluster_size
                        
                        # 基础可疑分
                        if use_trusted_anchor:
                            # 可信锚点模式：非良性簇更可疑
                            base_score = 0.55
                            reason_prefix = 'cluster:non_trusted_cluster'
                        elif size_ratio < 0.5:
                            # 明显的小簇
                            base_score = 0.5
                            reason_prefix = 'cluster:minority_group'
                        else:
                            # 较大的非良性簇
                            base_score = 0.3
                            reason_prefix = 'cluster:secondary_group'
                        
                        # [v5.1] 历史一致性调整
                        history_adjustment = self._get_history_adjustment(cid, label)
                        adjusted_score = base_score + history_adjustment
                        
                        scores[i] += adjusted_score * self.cluster_weight
                        reasons[i] = reason_prefix
                        
                        if history_adjustment != 0:
                            reasons[i] += f':hist_adj={history_adjustment:.2f}'
                    
                    # 检查簇分裂情况（只在非可信锚点模式下）
                    if not use_trusted_anchor:
                        label_idx = list(unique_labels).index(label)
                        current_count = counts[label_idx]
                        
                        if current_count == max_cluster_size and len(unique_labels) > 1:
                            num_largest = np.sum(counts == max_cluster_size)
                            if num_largest > 1:
                                scores[i] += 0.2 * self.cluster_weight
                                if not reasons[i]:
                                    reasons[i] = 'cluster:split_suspicious'
                        
                        # 最大簇也不足半数的情况
                        if label == largest_label and max_cluster_size < n * 0.5:
                            scores[i] += 0.15 * self.cluster_weight
                            if not reasons[i]:
                                reasons[i] = 'cluster:fragmented'
        
        # === 2. 全局中位数距离检测 [v5.1 优先级1.1 修复] ===
        # 当使用 trusted anchors 时，跳过这一步（避免被全局统计反噬）
        if fingerprints is not None and not use_trusted_anchor:
            global_median = np.median(fingerprints, axis=0)
            centers = cluster_result.get('centers', {})
            
            if centers:
                center_distances = {
                    label: np.linalg.norm(center - global_median)
                    for label, center in centers.items()
                }
                
                if center_distances:
                    mean_center_dist = np.mean(list(center_distances.values()))
                    
                    for i, label in enumerate(labels):
                        if label >= 0 and label in center_distances:
                            if center_distances[label] > mean_center_dist * 1.8:
                                scores[i] += 0.2 * self.cluster_weight
                                if reasons[i]:
                                    reasons[i] += ':far_from_global_median'
                                else:
                                    reasons[i] = 'cluster:far_from_global_median'
        
        # === 3. 距离异常判罚 ===
        if np.std(dists) > 0:
            dist_z_scores = (dists - np.mean(dists)) / (np.std(dists) + 1e-10)
            for i in range(n):
                if dist_z_scores[i] > 2.5:
                    scores[i] += 0.2 * self.cluster_weight * min(dist_z_scores[i] / 2.5, 1.5)
                    if not reasons[i]:
                        reasons[i] = 'cluster:far_from_center'
        
        # === 4. 偷懒检测 ===
        if lazy_det:
            lazy_scores = lazy_det.get('scores', {})
            for i, cid in enumerate(cids):
                lazy_score_info = lazy_scores.get(cid, {})
                lazy_score = lazy_score_info.get('score', 0) if isinstance(lazy_score_info, dict) else 0
                
                if cid in lazy_det.get('noise_clients', []):
                    scores[i] += 0.4
                    reasons[i] = 'lazy:noise'
                elif cid in lazy_det.get('replay_clients', []):
                    scores[i] += 0.4
                    reasons[i] = 'lazy:replay'
                elif cid in lazy_det.get('partial_clients', []):
                    scores[i] += 0.35
                    reasons[i] = 'lazy:partial'
        
        # === 5. 时序检测 ===
        if self.enable_temporal and temporal_det:
            for i, cid in enumerate(cids):
                temporal_score = temporal_det.get('temporal_scores', {}).get(cid, 0.0)
                if temporal_score > 0:
                    scores[i] += temporal_score
                    if cid in temporal_det.get('replay_suspects', []):
                        reasons[i] = 'temporal:replay'
        
        # === 6. 阈值判定 ===
        if self.strict_mode:
            threshold = {'early': 0.45, 'normal': 0.35, 'late': 0.30}.get(phase, 0.35)
        else:
            # 宽松模式：略高的阈值
            threshold = {'early': 0.50, 'normal': 0.40, 'late': 0.35}.get(phase, 0.40)
        
        is_anomaly = scores > threshold
        
        # === 7. 更新客户端风险分数 ===
        for i, cid in enumerate(cids):
            self.client_risk[cid] = self.client_risk.get(cid, 0.0) * 0.2 + scores[i]
        
        return {
            'client_ids': cids,
            'scores': scores,
            'is_anomaly': is_anomaly,
            'reasons': reasons,
            'n_anomalies': int(np.sum(is_anomaly)),
            'benign_label': benign_label if len(counts) > 0 else None,
            'use_trusted_anchor': use_trusted_anchor
        }
    
    def _update_label_history(self, cid: int, label: int):
        """[v5.1] 更新客户端的簇标签历史"""
        self.label_history[cid].append(label)
        if len(self.label_history[cid]) > self.history_window:
            self.label_history[cid].pop(0)
    
    def _get_history_adjustment(self, cid: int, current_label: int) -> float:
        """
        [v5.1] 基于历史一致性计算分数调整
        
        如果客户端在历史上一直在同一个簇，突然跳到另一个簇，可能更可疑
        如果客户端历史上一直在当前簇，则减少可疑度
        
        Returns:
            adjustment: [-0.15, 0.15]，正值增加可疑度，负值降低
        """
        history = self.label_history.get(cid, [])
        
        if len(history) < 2:
            return 0.0
        
        # 统计历史上的主要标签
        recent_history = history[-3:]  # 只看最近 3 轮
        if len(recent_history) < 2:
            return 0.0
        
        # 如果当前标签与历史一致，减少可疑度
        consistency_count = sum(1 for h in recent_history if h == current_label)
        consistency_ratio = consistency_count / len(recent_history)
        
        if consistency_ratio >= 0.8:
            # 高度一致 - 减少可疑度
            return -0.1
        elif consistency_ratio <= 0.2:
            # 突然变化 - 增加可疑度
            return 0.1
        else:
            return 0.0
    
    def add_to_blacklist(self, client_id: int):
        """将客户端加入黑名单"""
        self.blacklist.add(client_id)
    
    def is_blacklisted(self, client_id: int) -> bool:
        """检查客户端是否在黑名单"""
        return client_id in self.blacklist
    
    def reset_history(self):
        """[v5.1] 重置历史追踪"""
        self.label_history.clear()
