"""
外部攻击集成接口
================
用于集成外部攻击代码 (如 free_rider_attack) 来测试防御系统

用法:
    from fl_defense_framework.integration import DefenseWrapper, test_with_external_attack
    
    # 创建防御包装器
    defense = DefenseWrapper(num_clients=10)
    
    # 处理外部攻击产生的更新
    result = defense.process_round(client_updates, client_ids)
    
    # 获取聚合结果
    aggregated_update = result['aggregated_update']
"""
import numpy as np
from typing import Dict, List, Optional, Tuple

from .config.config import DefenseConfig
from .defense.nret import generate_nret, compute_fingerprint
from .defense.clustering import REFClustering
from .defense.threshold import AdaptiveThresholdManager
from .defense.lazy_detection import LazyDetector
from .defense.temporal import TemporalDetector
from .defense.anomaly import AnomalyDetector
from .fl.aggregation import AggregationMethods
from .utils.dp import DifferentialPrivacy


class DefenseWrapper:
    """
    防御系统包装器
    可以与任何外部FL系统集成
    """
    
    def __init__(self, num_clients: int = 100, config: Optional[DefenseConfig] = None):
        """
        Args:
            num_clients: 客户端数量
            config: 防御配置
        """
        self.num_clients = num_clients
        self.config = config or DefenseConfig()
        
        # 初始化防御组件
        self.threshold_mgr = AdaptiveThresholdManager(self.config.ema_alpha)
        self.anomaly_detector = AnomalyDetector(self.config.enable_temporal)
        self.temporal_detector = TemporalDetector(
            self.config.temporal_similarity_threshold,
            self.config.temporal_history_length
        ) if self.config.enable_temporal else None
        
        self.baseline_stats = None
        self.round_count = 0
        self.warmup_complete = False
    
    def process_round(self, client_updates: Dict[int, np.ndarray],
                     client_ids: Optional[List[int]] = None,
                     is_warmup: bool = False) -> Dict:
        """
        处理一轮联邦学习
        
        Args:
            client_updates: {client_id: update_vector} 字典
            client_ids: 可选的客户端ID列表 (用于指定顺序)
            is_warmup: 是否为warmup轮
        
        Returns:
            处理结果字典，包含聚合后的更新和检测信息
        """
        if client_ids is None:
            client_ids = list(client_updates.keys())
        
        # 生成NRET指纹
        results = []
        fingerprints = []
        
        for cid in client_ids:
            update = client_updates[cid]
            
            # 模拟多epoch更新序列 (实际中应该从客户端获取)
            updates_seq = [update]  # 简化处理
            nret_seq, hash_chain = generate_nret(updates_seq)
            fingerprint = compute_fingerprint(nret_seq)
            
            # 添加DP噪声
            noisy_fp = DifferentialPrivacy.add_laplace_noise(
                fingerprint, self.config.dp_epsilon, self.config.dp_sensitivity
            )
            
            results.append({
                'client_id': cid,
                'update': update,
                'fingerprint': noisy_fp,
                'nret_seq': nret_seq,
            })
            fingerprints.append(noisy_fp)
        
        self.round_count += 1
        phase = self.threshold_mgr.get_phase(self.round_count, 100)  # 假设100轮
        
        # Warmup阶段
        if is_warmup or self.round_count <= self.config.warmup_rounds:
            if self.round_count == self.config.warmup_rounds:
                self.threshold_mgr.initialize_from_warmup(results)
                self.baseline_stats = self.threshold_mgr.get_baseline_copy()
                self.warmup_complete = True
            
            # 直接FedAvg
            updates = [client_updates[cid] for cid in client_ids]
            aggregated = AggregationMethods.fedavg(updates)
            
            return {
                'aggregated_update': aggregated,
                'is_warmup': True,
                'detection': None,
                'excluded_clients': []
            }
        
        # 正常防御阶段
        # 1. 聚类
        cluster_result = REFClustering.cluster(np.array(fingerprints), 'kmeans', 2)
        cluster_result['client_ids'] = client_ids
        
        # 2. 偷懒检测
        lazy_det = None
        if self.config.enable_lazy_detection and self.baseline_stats:
            detector = LazyDetector(self.baseline_stats, self.threshold_mgr.thresholds)
            lazy_det = detector.detect(results, phase)
        
        # 3. 时序检测
        temporal_det = None
        if self.config.enable_temporal and self.temporal_detector:
            temporal_det = self.temporal_detector.detect(results)
        
        # 4. 综合检测
        detection = self.anomaly_detector.detect(
            cluster_result, lazy_det, temporal_det, phase,
            fingerprints=np.array(fingerprints)
        )
        
        # 5. 聚合
        valid_idx = [i for i, anom in enumerate(detection['is_anomaly']) if not anom]
        excluded = [client_ids[i] for i, anom in enumerate(detection['is_anomaly']) if anom]
        
        if not valid_idx:
            # 保守模式
            valid_idx = np.argsort(detection['scores'])[:max(1, len(client_ids) // 3)].tolist()
        
        valid_updates = [client_updates[client_ids[i]] for i in valid_idx]
        valid_scores = detection['scores'][valid_idx]
        valid_reasons = [detection['reasons'][i] for i in valid_idx]
        
        if self.config.aggregation_method == 'risk_aware':
            aggregated = AggregationMethods.risk_aware(
                valid_updates, valid_scores, valid_reasons
            )
        elif self.config.aggregation_method == 'median':
            aggregated = AggregationMethods.coordinate_median(valid_updates)
        else:
            aggregated = AggregationMethods.fedavg(valid_updates)
        
        # 更新基线
        valid_results = [results[i] for i in valid_idx]
        self.threshold_mgr.update_adaptive(valid_results, self.round_count)
        self.baseline_stats = self.threshold_mgr.get_baseline_copy()
        
        return {
            'aggregated_update': aggregated,
            'is_warmup': False,
            'detection': detection,
            'excluded_clients': excluded,
            'n_anomalies': detection['n_anomalies']
        }
    
    def reset(self):
        """重置防御状态"""
        self.threshold_mgr = AdaptiveThresholdManager(self.config.ema_alpha)
        self.anomaly_detector = AnomalyDetector(self.config.enable_temporal)
        if self.config.enable_temporal:
            self.temporal_detector = TemporalDetector(
                self.config.temporal_similarity_threshold,
                self.config.temporal_history_length
            )
        self.baseline_stats = None
        self.round_count = 0
        self.warmup_complete = False


def test_with_external_attack(attack_module, defense_config: Optional[DefenseConfig] = None):
    """
    使用外部攻击模块测试防御系统
    
    Args:
        attack_module: 外部攻击模块 (需要实现特定接口)
        defense_config: 防御配置
    
    示例用法:
        from free_rider_attack import FreeRiderAttack
        results = test_with_external_attack(FreeRiderAttack())
    """
    print("这是一个示例函数，需要根据具体的攻击模块接口进行实现")
    print("请参考 DefenseWrapper 类的用法来集成你的攻击代码")
    
    # 示例代码框架
    """
    defense = DefenseWrapper(num_clients=100, config=defense_config)
    
    for round_idx in range(num_rounds):
        # 从攻击模块获取客户端更新
        client_updates = attack_module.get_round_updates(round_idx)
        
        # 使用防御系统处理
        result = defense.process_round(client_updates)
        
        # 应用聚合后的更新
        attack_module.apply_update(result['aggregated_update'])
        
        # 记录检测结果
        if result['detection']:
            print(f"Round {round_idx}: Excluded {result['excluded_clients']}")
    """
    pass
