"""联邦学习服务器模块 (v5.0 - 软聚合 + 预聚合熔断)

v5.0 关键改进：
1. 软聚合 - 不再硬剔除，而是降低风险客户端的权重
2. 预聚合熔断 - dry_run 检测，事前阻止而非事后回滚
3. Head 方向一致性 - 检测分类头更新方向突变
4. 快速风险衰减 - 让误伤的诚实节点快速恢复
5. Probation 机制 - 严进宽出的历史管理
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import copy
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

from models.base import get_model
from defense.clustering import REFClustering
from defense.threshold import AdaptiveThresholdManager
from defense.lazy_detection import LazyDetector
from defense.temporal import TemporalDetector
from defense.anomaly import AnomalyDetector
from defense.performance_validator import PerformanceValidator
from fl.aggregation import AggregationMethods


# ==================== 历史一致性追踪器 (v5.0) ====================

class HistoryTracker:
    """
    历史一致性追踪器 (v5.0)
    
    改进：
    - Probation 机制：被冻结的客户端可以通过连续表现好来解冻
    - 严进宽出：更新历史严格，解冻相对宽松
    """
    
    def __init__(self, window_size: int = 3, consistency_threshold: float = 0.7,
                 probation_rounds: int = 3):
        self.window_size = window_size
        self.consistency_threshold = consistency_threshold
        self.probation_rounds = probation_rounds
        
        self.fingerprint_history = defaultdict(list)
        self.cluster_history = defaultdict(list)
        self.position_history = defaultdict(list)
        
        # [v5.0] Probation 机制
        self.frozen_clients = set()
        self.probation_progress = defaultdict(int)  # {cid: consecutive_good_rounds}
    
    def update(self, client_id: int, fingerprint: np.ndarray, 
               cluster_label: int, dist_to_center: float,
               score: float = 0.0, force: bool = False):
        """[v5.0] 有条件更新 + Probation"""
        
        # [v5.0] 严进：只有非常干净的节点才更新历史
        if not force and score >= 0.2:
            self.frozen_clients.add(client_id)
            self.probation_progress[client_id] = 0  # 重置进度
            return
        
        # [v5.0] 宽出：连续表现好可以解冻
        if client_id in self.frozen_clients:
            if score < 0.15:
                self.probation_progress[client_id] += 1
                if self.probation_progress[client_id] >= self.probation_rounds:
                    # 解冻！
                    self.frozen_clients.discard(client_id)
                    self.probation_progress[client_id] = 0
                    print(f"    [PROBATION] Client {client_id} restored after {self.probation_rounds} good rounds")
            else:
                self.probation_progress[client_id] = 0  # 重置
            return  # 冻结期间不更新历史
        
        # 正常更新
        self.fingerprint_history[client_id].append(fingerprint.copy())
        self.cluster_history[client_id].append(cluster_label)
        self.position_history[client_id].append(dist_to_center)
        
        if len(self.fingerprint_history[client_id]) > self.window_size:
            self.fingerprint_history[client_id].pop(0)
            self.cluster_history[client_id].pop(0)
            self.position_history[client_id].pop(0)
    
    def is_consistent(self, client_id: int, current_fingerprint: np.ndarray,
                      current_cluster: int) -> bool:
        history = self.fingerprint_history.get(client_id, [])
        cluster_hist = self.cluster_history.get(client_id, [])
        
        if len(history) < 2:
            return False
        
        if client_id in self.frozen_clients:
            return False
        
        cluster_consistency = sum(1 for c in cluster_hist if c == current_cluster) / len(cluster_hist)
        
        fp_distances = [np.linalg.norm(current_fingerprint - fp) for fp in history]
        avg_fp_distance = np.mean(fp_distances)
        
        if len(history) >= 2:
            historical_distances = []
            for i in range(len(history)):
                for j in range(i + 1, len(history)):
                    historical_distances.append(np.linalg.norm(history[i] - history[j]))
            baseline_distance = np.mean(historical_distances) if historical_distances else 1.0
        else:
            baseline_distance = 1.0
        
        fp_consistent = avg_fp_distance < baseline_distance * 2.5
        
        return cluster_consistency >= self.consistency_threshold or fp_consistent
    
    def get_stability_score(self, client_id: int) -> float:
        if client_id in self.frozen_clients:
            return 0.0
        
        position_hist = self.position_history.get(client_id, [])
        
        if len(position_hist) < 2:
            return 0.5
        
        variance = np.var(position_hist)
        stability = 1.0 / (1.0 + variance * 10)
        
        return stability
    
    def is_frozen(self, client_id: int) -> bool:
        return client_id in self.frozen_clients
    
    def clear(self):
        self.fingerprint_history.clear()
        self.cluster_history.clear()
        self.position_history.clear()
        self.frozen_clients.clear()
        self.probation_progress.clear()


# ==================== 频域分析模块 ====================

class SpectralAnalyzer:
    """频域分析器"""
    
    def __init__(self, hf_threshold_ratio: float = 0.5):
        self.hf_threshold_ratio = hf_threshold_ratio
        self._first_conv_info = None
    
    def find_first_conv_layer(self, model) -> Optional[Dict]:
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d)):
                target_param_name = f"{name}.weight"
                idx = 0
                for pname, param in model.named_parameters():
                    size = param.numel()
                    if pname == target_param_name:
                        return {
                            'name': pname,
                            'shape': tuple(param.shape),
                            'start_idx': idx,
                            'end_idx': idx + size,
                        }
                    idx += size
        return None
    
    def extract_first_layer_update(self, model, update: np.ndarray) -> Tuple[np.ndarray, Tuple]:
        if self._first_conv_info is None:
            self._first_conv_info = self.find_first_conv_layer(model)
        
        info = self._first_conv_info
        if info is None:
            fallback = update[:min(1000, len(update))]
            return fallback, (len(fallback),)
        
        layer_update = update[info['start_idx']:info['end_idx']]
        return layer_update, info['shape']
    
    def compute_spectral_features(self, layer_update: np.ndarray, shape: Tuple) -> Dict[str, float]:
        if len(layer_update) < 10:
            return {'hf_ratio': 0.0}
        
        try:
            if len(shape) >= 3:
                delta = layer_update.reshape(shape)
                spec = np.fft.rfft(delta, axis=-1)
                power = (np.abs(spec) ** 2).sum(axis=tuple(range(len(shape)-1)))
            else:
                spec = np.fft.rfft(layer_update)
                power = np.abs(spec) ** 2
        except Exception:
            spec = np.fft.rfft(layer_update)
            power = np.abs(spec) ** 2
        
        if len(power) > 1:
            power = power[1:]
        
        if len(power) < 2:
            return {'hf_ratio': 0.0}
        
        total_energy = power.sum() + 1e-10
        hf_start = max(1, int(len(power) * self.hf_threshold_ratio))
        hf_ratio = power[hf_start:].sum() / total_energy
        
        return {'hf_ratio': float(hf_ratio)}
    
    def detect_anomalies(self, spectral_features: List[Dict[str, float]]) -> Dict:
        n = len(spectral_features)
        if n < 3:
            return {'is_anomaly': np.zeros(n, dtype=bool), 'z_scores': np.zeros(n)}
        
        hf_ratios = np.array([f['hf_ratio'] for f in spectral_features])
        median_hf = np.median(hf_ratios)
        mad_hf = np.median(np.abs(hf_ratios - median_hf))
        
        if mad_hf < 1e-6:
            thr = np.percentile(hf_ratios, 90)
            is_anomaly = hf_ratios > thr
            z_scores = (hf_ratios - median_hf) / (np.std(hf_ratios) + 1e-10)
        else:
            z_scores = (hf_ratios - median_hf) / (1.4826 * mad_hf)
            is_anomaly = z_scores > 2.0
        
        return {'is_anomaly': is_anomaly, 'z_scores': z_scores}
    
    def reset_cache(self):
        self._first_conv_info = None


# ==================== 分层 + 频域 + 方向检测器 (v5.0) ====================

class LayerwiseSpectralDetector:
    """
    分层 + 频域 + Head方向检测器 (v5.0)
    
    改进：
    - Head 方向一致性检测（余弦相似度）
    - 移除 high_risk 硬标记
    - 软分数输出，用于软聚合
    """
    
    def __init__(self,
                 ema_alpha: float = 0.35,
                 combined_threshold: float = 0.45,
                 min_suspicious_rounds: int = 1,
                 anomaly_z_threshold: float = 1.8,
                 history_window: int = 3,
                 head_cosine_penalty: float = 0.3):  # [v5.0]
        
        self.ema_alpha = ema_alpha
        self.combined_threshold = combined_threshold
        self.min_suspicious_rounds = min_suspicious_rounds
        self.anomaly_z_threshold = anomaly_z_threshold
        self.head_cosine_penalty = head_cosine_penalty
        
        self.spectral_analyzer = SpectralAnalyzer(hf_threshold_ratio=0.5)
        self.history_tracker = HistoryTracker(window_size=history_window, probation_rounds=3)
        
        self.combined_scores = defaultdict(float)
        self.suspicious_rounds = defaultdict(int)
        
        # [v5.0] Head 方向追踪
        self.last_head_updates = {}
        
        self.last_spectral_result = None
    
    def _extract_head_update(self, update: np.ndarray, model) -> Optional[np.ndarray]:
        """提取 Head 层更新"""
        idx = 0
        head_start = None
        
        for name, param in model.named_parameters():
            size = param.numel()
            name_lower = name.lower()
            
            # 找到 head/classifier/fc 层
            if any(p in name_lower for p in ['classifier', 'head', 'fc', 'output']):
                if head_start is None:
                    head_start = idx
            
            idx += size
        
        if head_start is not None:
            return update[head_start:]
        
        # 备用：取最后 10% 作为 head
        head_size = max(100, len(update) // 10)
        return update[-head_size:]
    
    def detect(self, client_results: List[Dict], model, 
               cluster_result: Dict = None,
               trusted_client_ids: List[int] = None) -> Dict:
        """v5.0+ 检测 - 输出软分数用于软聚合，支持 trusted anchors"""
        client_ids = [r['client_id'] for r in client_results]
        n = len(client_ids)
        
        # 1. 提取分层指纹
        body_fps = np.array([r.get('fingerprint_body', np.zeros(10)) for r in client_results])
        head_fps = np.array([r.get('fingerprint_head', np.zeros(10)) for r in client_results])
        full_fps = np.array([r.get('fingerprint', np.zeros(10)) for r in client_results])
        
        # 2. 分层异常检测（使用 trusted anchors 计算中心）
        body_result = self._detect_fingerprint_anomalies(body_fps, client_ids, trusted_client_ids)
        head_result = self._detect_fingerprint_anomalies(head_fps, client_ids, trusted_client_ids)
        
        # 3. 频域异常检测
        spectral_features = []
        for r in client_results:
            update = r.get('update', np.zeros(100))
            layer_update, shape = self.spectral_analyzer.extract_first_layer_update(model, update)
            features = self.spectral_analyzer.compute_spectral_features(layer_update, shape)
            spectral_features.append(features)
        
        spectral_result = self.spectral_analyzer.detect_anomalies(spectral_features)
        self.last_spectral_result = spectral_result
        
        # 4. 聚类信息
        cluster_labels = cluster_result.get('labels', np.zeros(n)) if cluster_result else np.zeros(n)
        
        # [v5.0+] 使用 trusted anchors 计算中心（方案 B 核心）
        cluster_center = np.median(full_fps, axis=0)
        if trusted_client_ids and len(trusted_client_ids) >= 2:
            tset = set(trusted_client_ids)
            mask = np.array([cid in tset for cid in client_ids])
            if mask.sum() >= 2:
                cluster_center = np.median(full_fps[mask], axis=0)
                # print(f"    [TRUSTED-CENTER] Using {mask.sum()} trusted clients for center")
        
        # 5. 三路融合 + Head方向 (v5.0)
        is_anomaly = np.zeros(n, dtype=bool)
        scores = np.zeros(n)
        reasons = [''] * n
        
        for i, cid in enumerate(client_ids):
            head_anom = head_result['is_anomaly'][i]
            body_anom = body_result['is_anomaly'][i]
            spec_anom = spectral_result['is_anomaly'][i]
            
            dist_to_center = np.linalg.norm(full_fps[i] - cluster_center)
            
            # [v5.0] Head 方向一致性检测
            update = client_results[i].get('update', None)
            head_cosine_score = 0.0
            
            if update is not None:
                current_head = self._extract_head_update(update, model)
                if current_head is not None and cid in self.last_head_updates:
                    prev_head = self.last_head_updates[cid]
                    if len(current_head) == len(prev_head):
                        norm_a = np.linalg.norm(current_head)
                        norm_b = np.linalg.norm(prev_head)
                        if norm_a > 1e-6 and norm_b > 1e-6:
                            cos_sim = np.dot(current_head, prev_head) / (norm_a * norm_b)
                            # 方向突变（负余弦）
                            if cos_sim < -0.2:
                                head_cosine_score = self.head_cosine_penalty
                
                # 更新缓存
                if current_head is not None:
                    self.last_head_updates[cid] = current_head.copy()
            
            # 历史一致性
            is_consistent = self.history_tracker.is_consistent(cid, full_fps[i], int(cluster_labels[i]))
            stability = self.history_tracker.get_stability_score(cid)
            
            round_score = 0.0
            reason = ''
            
            # [v5.0] 融合逻辑（不再使用 high_risk 硬标记）
            if head_anom:
                if is_consistent and stability > 0.7:
                    round_score = 0.25
                    reason = 'head_consistent'
                elif spec_anom:
                    round_score = 1.0
                    reason = 'head+spectral'
                else:
                    round_score = 0.65
                    reason = 'head_only'
            elif body_anom and spec_anom:
                if is_consistent and stability > 0.7:
                    round_score = 0.2
                    reason = 'body+spectral_consistent'
                else:
                    round_score = 0.55
                    reason = 'body+spectral'
            elif spec_anom:
                round_score = 0.3
                reason = 'spectral_only'
            elif body_anom:
                if is_consistent:
                    round_score = 0.0
                    reason = ''
                else:
                    round_score = 0.15
                    reason = 'body_only'
            
            # [v5.0] 加入 Head 方向惩罚
            if head_cosine_score > 0:
                round_score = max(round_score, head_cosine_score)
                if not reason:
                    reason = 'head_direction_flip'
            
            # EMA 更新
            self.combined_scores[cid] = (
                self.ema_alpha * round_score +
                (1 - self.ema_alpha) * self.combined_scores[cid]
            )
            
            scores[i] = self.combined_scores[cid]
            reasons[i] = reason
            
            # 累积可疑轮数
            if round_score >= 0.4:
                self.suspicious_rounds[cid] += 1
            else:
                self.suspicious_rounds[cid] = max(0, self.suspicious_rounds[cid] - 1)
            
            # 更新历史
            self.history_tracker.update(cid, full_fps[i], int(cluster_labels[i]), dist_to_center,
                                        score=round_score, force=False)
        
        # [v5.0] 最终判定（用于硬剔除的保底）
        is_anomaly = (
            (scores > self.combined_threshold) & 
            (np.array([self.suspicious_rounds[cid] for cid in client_ids]) >= self.min_suspicious_rounds)
        )
        
        return {
            'client_ids': client_ids,
            'is_anomaly': is_anomaly,
            'scores': scores,  # [v5.0] 这个分数用于软聚合
            'reasons': reasons,
            'n_anomalies': int(np.sum(is_anomaly)),
        }
    
    def _detect_fingerprint_anomalies(self, fingerprints: np.ndarray,
                                        client_ids: List[int] = None,
                                        trusted_client_ids: List[int] = None) -> Dict:
        n = len(fingerprints)
        if n < 2:
            return {'is_anomaly': np.zeros(n, dtype=bool), 'z_scores': np.zeros(n)}
        
        # [v5.0+] 使用 trusted anchors 计算中心
        if trusted_client_ids and client_ids and len(trusted_client_ids) >= 2:
            tset = set(trusted_client_ids)
            mask = np.array([cid in tset for cid in client_ids])
            if mask.sum() >= 2:
                center = np.median(fingerprints[mask], axis=0)
            else:
                center = np.median(fingerprints, axis=0)
        else:
            center = np.median(fingerprints, axis=0)
        
        distances = np.array([np.linalg.norm(fp - center) for fp in fingerprints])
        
        median_dist = np.median(distances)
        mad = np.median(np.abs(distances - median_dist)) + 1e-10
        
        z_scores = (distances - median_dist) / (1.4826 * mad)
        is_anomaly = z_scores > self.anomaly_z_threshold
        
        return {'is_anomaly': is_anomaly, 'z_scores': z_scores}
    
    def reset(self):
        self.combined_scores.clear()
        self.suspicious_rounds.clear()
        self.spectral_analyzer.reset_cache()
        self.history_tracker.clear()
        self.last_head_updates.clear()


# ==================== 软聚合方法 (v5.0) ====================

class SoftAggregation:
    """
    软聚合 (v5.0)
    
    不再硬剔除，而是根据风险分数降低权重
    """
    
    @staticmethod
    def risk_weighted_average(updates: List[np.ndarray], 
                               risk_scores: np.ndarray,
                               risk_decay_factor: float = 5.0) -> np.ndarray:
        """
        风险加权平均
        
        risk=0.0 -> weight=1.0
        risk=0.5 -> weight≈0.08
        risk=0.8 -> weight≈0.02
        """
        n = len(updates)
        if n == 0:
            return np.zeros_like(updates[0]) if updates else np.array([])
        
        # 基础权重
        base_weights = np.ones(n) / n
        
        # 风险衰减：exp(-decay * risk)
        risk_factors = np.exp(-risk_decay_factor * risk_scores)
        
        # 最终权重
        final_weights = base_weights * risk_factors
        final_weights = final_weights / (np.sum(final_weights) + 1e-10)
        
        # 加权聚合
        aggregated = np.zeros_like(updates[0])
        for u, w in zip(updates, final_weights):
            aggregated += u * w
        
        return aggregated


# ==================== 服务器 (v5.0) ====================

class FLServer:
    """联邦学习服务器 (v5.0)"""
    
    def __init__(self, model_class, device: str = 'cuda',
                 enable_lazy_detection: bool = True,
                 enable_adaptive: bool = True,
                 enable_temporal: bool = True,
                 enable_layerwise: bool = True,
                 enable_spectral: bool = True,
                 min_valid_ratio: float = 0.3,
                 ema_alpha: float = 0.3,
                 num_classes: int = 10,
                 input_shape: Tuple[int, int, int] = (3, 32, 32),
                 strict_mode: bool = True,
                 data_type: str = 'image',
                 cluster_metric: str = 'wasserstein',
                 accuracy_drop_threshold: float = 0.10,
                 risk_decay_factor: float = 5.0,      # [v5.0]
                 score_decay_rate: float = 0.5,       # [v5.0]
                 enable_performance_validation: bool = False,  # [v5.0+] 性能验证开关
                 perf_weight: float = 0.5):           # [v5.0+] 性能风险权重
        
        self.device = device
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.data_type = data_type
        self.cluster_metric = cluster_metric
        self.enable_layerwise = enable_layerwise
        self.enable_spectral = enable_spectral
        self.accuracy_drop_threshold = accuracy_drop_threshold
        self.risk_decay_factor = risk_decay_factor
        self.score_decay_rate = score_decay_rate
        
        self.model = self._create_model(model_class, num_classes, input_shape)
        self.model_class = model_class
        
        self.enable_lazy_detection = enable_lazy_detection
        self.enable_temporal = enable_temporal
        self.threshold_mgr = AdaptiveThresholdManager(ema_alpha)
        self.anomaly_detector = AnomalyDetector(enable_temporal, strict_mode=strict_mode)
        self.temporal_detector = TemporalDetector() if enable_temporal else None
        
        # [v5.0] 检测器
        self.layerwise_spectral_detector = LayerwiseSpectralDetector(
            ema_alpha=0.35,
            combined_threshold=0.45,
            min_suspicious_rounds=1,
            anomaly_z_threshold=1.8,
            history_window=3,
            head_cosine_penalty=0.3
        ) if (enable_layerwise or enable_spectral) else None
        
        self.baseline_stats = None
        self.min_valid_ratio = min_valid_ratio
        self.last_fingerprints = None
        self.last_cluster_result = None
        self.last_trusted_ids = []  # [v5.0+] 可信锚点缓存
        
        # [v5.0] 风险追踪（用于软聚合）
        self.client_risk = defaultdict(float)
        
        # [v5.0+] 性能验证（默认关闭，确保不影响当前最好的 5.0 实验）
        self.enable_performance_validation = enable_performance_validation
        self.perf_weight = perf_weight
        self.performance_validator = None  # 在 set_testloader() 中初始化
        
        # 熔断相关
        self.accuracy_history = []
        self.last_safe_weights = None
        self.testloader = None
        
        print(f"  [SERVER] Model: {model_class.__name__} (v5.0+ Soft Aggregation)")
        print(f"  [SERVER] Params: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"  [SERVER] Risk Decay Factor: {risk_decay_factor}, Score Decay: {score_decay_rate}")
        print(f"  [SERVER] Performance Validation: {'Enabled' if enable_performance_validation else 'Disabled'} (weight={perf_weight})")
    
    def _create_model(self, model_class, num_classes: int, input_shape: Tuple[int, int, int]):
        try:
            model = model_class(num_classes=num_classes, input_shape=input_shape)
        except TypeError:
            model = model_class(num_classes=num_classes)
        return model.to(self.device)
    
    def get_global_weights(self) -> dict:
        return copy.deepcopy(self.model.state_dict())
    
    def save_checkpoint(self):
        self.last_safe_weights = copy.deepcopy(self.model.state_dict())
    
    def set_testloader(self, testloader):
        """[v5.0+] 设置测试集（用于预聚合检查和性能验证）"""
        self.testloader = testloader
        
        # [v5.0+] 如果启用性能验证，初始化性能验证器
        if self.enable_performance_validation and self.performance_validator is None:
            self.performance_validator = PerformanceValidator(
                validation_loader=testloader,
                device=self.device,
                performance_threshold=0.03,
                gradient_alignment_weight=0.3,
                fast_eval_samples=1000  # 提高采样数减少抖动
            )
            print(f"  [SERVER] Performance validator enabled (weight={self.perf_weight})")
    
    def learn_baseline(self, results: List[Dict], num_std: float = 2.0) -> Dict:
        thresholds = self.threshold_mgr.initialize_from_warmup(results, num_std)
        self.baseline_stats = self.threshold_mgr.get_baseline_copy()
        print(f"  [BASELINE] Learned from {len(results)} clients")
        return thresholds
    
    def update_baseline(self, results: List[Dict], round_num: int = 0):
        self.threshold_mgr.update_adaptive(results, round_num)
        self.baseline_stats = self.threshold_mgr.get_baseline_copy()
    
    def cluster_fingerprints(self, fingerprints: List[np.ndarray], client_ids: List[int]) -> Dict:
        """[v5.1] 聚类指纹，自动选择合适的 metric 和 method"""
        self.last_fingerprints = np.array(fingerprints)
        
        # [v5.1] 根据数据类型和指纹形状选择 metric
        # 如果指纹是序列（长度 > 6），使用 trajectory
        fp_dim = len(fingerprints[0]) if len(fingerprints) > 0 else 0
        
        if fp_dim > 6:
            # 学习轨迹（h_seq）- 使用 trajectory 距离
            actual_metric = 'trajectory'
        else:
            # 6 维 summary - 使用配置的 metric
            actual_metric = self.cluster_metric
        
        result = REFClustering.cluster(
            self.last_fingerprints, 
            method='agglomerative',  # [v5.1] 统一使用 agglomerative 确保 metric 生效
            n_clusters=2, 
            metric=actual_metric
        )
        result['client_ids'] = client_ids
        self.last_cluster_result = result
        return result
    
    def detect_lazy(self, results: List[Dict], phase: str = 'normal') -> Optional[Dict]:
        if not self.enable_lazy_detection or not self.baseline_stats:
            return None
        detector = LazyDetector(self.baseline_stats, self.threshold_mgr.thresholds)
        return detector.detect(results, phase)
    
    def detect_temporal(self, results: List[Dict]) -> Optional[Dict]:
        if not self.enable_temporal or self.temporal_detector is None:
            return None
        return self.temporal_detector.detect(results)
    
    def detect_layerwise_spectral(self, results: List[Dict]) -> Optional[Dict]:
        if self.layerwise_spectral_detector is None:
            return None
        
        # [v5.0+] 获取 trusted anchors
        trusted_ids = []
        if self.enable_performance_validation and self.performance_validator is not None:
            try:
                trusted_ids = self.performance_validator.get_trusted_anchors(
                    self.model, results, top_k=max(2, int(len(results) * 0.3))
                )
            except Exception as e:
                print(f"    [TRUSTED-ANCHORS] Error: {e}")
        
        self.last_trusted_ids = trusted_ids

        return self.layerwise_spectral_detector.detect(
            results, self.model, self.last_cluster_result, 
            trusted_client_ids=trusted_ids
        )
    
    def detect_anomalies(self, cluster_result: Dict, 
                        lazy_det: Optional[Dict] = None,
                        temporal_det: Optional[Dict] = None, 
                        layerwise_spectral_det: Optional[Dict] = None,
                        phase: str = 'normal') -> Dict:
        base_detection = self.anomaly_detector.detect(
            cluster_result, lazy_det, temporal_det, phase,
            fingerprints=self.last_fingerprints,
            trusted_client_ids=self.last_trusted_ids
        )
        
        if layerwise_spectral_det is not None:
            base_detection = self._fuse_detections(base_detection, layerwise_spectral_det)
        
        # [v5.0] 更新客户端风险分数
        self._update_client_risk(base_detection)
        
        return base_detection
    
    def _fuse_detections(self, base_det: Dict, ls_det: Dict) -> Dict:
        """融合检测结果（v5.0+）

        关键修复：
        - 不再要求 ls_det 先“硬判为异常”才参与融合
        - 始终融合软分数（scores），让软聚合在“多数恶意/信号偏弱”时也能获得风险梯度
        """
        if ls_det is None:
            return base_det

        result = base_det.copy()
        n = len(ls_det.get('client_ids', base_det.get('client_ids', [])))

        base_anomaly = np.array(base_det.get('is_anomaly', np.zeros(n, dtype=bool)))
        ls_anomaly = np.array(ls_det.get('is_anomaly', np.zeros(n, dtype=bool)))
        result['is_anomaly'] = np.logical_or(base_anomaly, ls_anomaly)

        base_scores = np.array(base_det.get('scores', np.zeros(n)))
        ls_scores = np.array(ls_det.get('scores', np.zeros(n)))
        fused_scores = np.maximum(base_scores, ls_scores)
        result['scores'] = fused_scores

        base_reasons = base_det.get('reasons', [''] * n)
        ls_reasons = ls_det.get('reasons', [''] * n)
        fused_reasons = []
        for i in range(n):
            # 谁的分数更高，就更倾向于用谁的 reason
            if ls_scores[i] > base_scores[i] and ls_reasons[i]:
                fused_reasons.append(ls_reasons[i])
            else:
                fused_reasons.append(base_reasons[i] or ls_reasons[i])
        result['reasons'] = fused_reasons

        result['n_anomalies'] = int(np.sum(result['is_anomaly']))
        return result
    
    def _update_client_risk(self, detection: Dict):
        """[v5.0] 更新客户端风险分数，快速衰减"""
        cids = detection['client_ids']
        scores = detection.get('scores', np.zeros(len(cids)))
        
        for i, cid in enumerate(cids):
            # 更新风险
            new_risk = float(scores[i])
            
            # EMA 更新
            old_risk = self.client_risk[cid]
            self.client_risk[cid] = 0.4 * new_risk + 0.6 * old_risk
            
            # [v5.0] 快速衰减：如果本轮表现好，风险快速下降
            if new_risk < 0.3:
                self.client_risk[cid] *= self.score_decay_rate
    
    def aggregate(self, results: List[Dict], detection: Dict,
                 method: str = 'soft_risk_aware', exclude_anomaly: bool = True) -> Dict:
        """
        [v5.0+] 软聚合（支持性能验证）
        
        - 不再完全剔除客户端
        - 根据风险分数降低权重
        - 只有非常高风险（is_anomaly=True）才硬剔除
        - [v5.0+] 可选的性能验证风险融合
        """
        cids = detection['client_ids']
        is_anomaly = detection['is_anomaly']
        scores = detection.get('scores', np.zeros(len(cids)))
        reasons = detection.get('reasons', [''] * len(cids))
        
        if not isinstance(scores, np.ndarray):
            scores = np.array(scores)
        
        # [v5.0] 只硬剔除高置信度异常（保底）
        if exclude_anomaly:
            valid_idx = [i for i, cid in enumerate(cids) 
                        if not is_anomaly[i] and not self.anomaly_detector.is_blacklisted(cid)]
        else:
            valid_idx = list(range(len(cids)))
        
        min_valid = max(1, int(len(cids) * self.min_valid_ratio))
        conservative_mode = False
        
        if len(valid_idx) < min_valid:
            conservative_mode = True
            # 选择分数最低的客户端
            valid_idx = np.argsort(scores)[:min_valid].tolist()
            print(f"  [CONSERVATIVE] Using top {min_valid} lowest-risk clients")
        
        if not valid_idx:
            return {'aggregated': False, 'conservative_mode': conservative_mode}
        
        updates = [results[i]['update'] for i in valid_idx]
        valid_cids = [cids[i] for i in valid_idx]
        valid_scores = scores[valid_idx]
        
        # [v5.0+] 性能验证风险融合
        perf_risk_map = {}
        if self.enable_performance_validation and self.performance_validator is not None:
            try:
                # 只验证有效客户端
                valid_results = [results[i] for i in valid_idx]
                # 让 validator 自己用同一套 fast eval 算基准（保证一致性）
                perf_det = self.performance_validator.validate_all_clients(
                    self.model, valid_results, base_accuracy=None
                )
                
                # 直接使用 performance_risks（已融合 alignment）
                for cid, pr in zip(perf_det['client_ids'], perf_det['performance_risks']):
                    perf_risk_map[cid] = float(pr)
                
                print(f"  [PERF-VALID] Evaluated {len(valid_cids)} clients")
            except Exception as e:
                print(f"  [PERF-VALID] Error: {e}")
        
        # [v5.0+] 获取风险分数用于软聚合（融合性能风险）
        risk_scores = []
        for cid in valid_cids:
            old_risk = float(self.client_risk.get(cid, 0.0))
            
            if cid in perf_risk_map:
                # 有性能风险数据：融合
                pr = float(perf_risk_map[cid])
                # 稳定优先公式：max(old, weighted_blend)
                blended = self.perf_weight * pr + (1 - self.perf_weight) * old_risk
                final_risk = max(old_risk, blended)
            else:
                # 没有性能风险数据：使用原始风险
                final_risk = old_risk
            
            risk_scores.append(final_risk)
        
        risk_scores = np.array(risk_scores)
        
        print(f"  [SERVER] Soft aggregating {len(updates)} updates (method={method})")
        
        # [v5.0+] 预聚合熔断检查（带恢复机制）
        if self.testloader is not None and len(self.accuracy_history) > 0:
            meltdown = self._check_meltdown(updates, risk_scores, method)
            if meltdown:
                # [v5.0+] 尝试恢复
                recovered = self._recover_from_meltdown(updates, valid_cids, risk_scores, method)
                if recovered is None:
                    print(f"  [MELTDOWN] Unrecoverable. Dropping this round.")
                    return {'aggregated': False, 'reason': 'meltdown_prevention'}
                
                updates, valid_cids, risk_scores = recovered
                print(f"  [MELTDOWN-RECOVER] Retrying with {len(updates)} lowest-risk clients")
        
        # [v5.0] 执行软聚合
        if conservative_mode:
            aggregated = AggregationMethods.coordinate_median(updates)
        elif method == 'soft_risk_aware':
            aggregated = SoftAggregation.risk_weighted_average(
                updates, risk_scores, self.risk_decay_factor
            )
        elif method == 'fedavg':
            aggregated = AggregationMethods.fedavg(updates)
        elif method == 'median':
            aggregated = AggregationMethods.coordinate_median(updates)
        else:
            aggregated = SoftAggregation.risk_weighted_average(
                updates, risk_scores, self.risk_decay_factor
            )
        
        self._apply_update(aggregated)
        
        return {
            'aggregated': True,
            'method': method,
            'n_updates': len(updates),
            'conservative_mode': conservative_mode
        }
    
    def _check_meltdown(self, updates: List[np.ndarray], risk_scores: np.ndarray, method: str) -> bool:
        """[v5.0+] 预聚合熔断检查（修复口径一致性）"""
        # 创建临时模型
        temp_model = copy.deepcopy(self.model)
        
        # 计算聚合更新
        if method == 'soft_risk_aware':
            aggregated = SoftAggregation.risk_weighted_average(updates, risk_scores, self.risk_decay_factor)
        else:
            aggregated = np.mean(updates, axis=0)
        
        # 临时应用
        self._apply_update_to_model(temp_model, aggregated)
        
        # [v5.0+] 关键修复：prev_acc 也用同样的 500 samples 快评（口径一致）
        prev_acc = self._evaluate_model(self.model)  # 用同样的快评方式
        temp_acc = self._evaluate_model(temp_model)
        
        # 检查跌幅
        drop = prev_acc - temp_acc
        
        if drop > self.accuracy_drop_threshold:
            print(f"    [DRY-RUN] Would drop {drop*100:.1f}% (from {prev_acc*100:.1f}% to {temp_acc*100:.1f}%)")
            return True
        
        return False
    
    def _recover_from_meltdown(self, updates: List[np.ndarray], 
                               cids: List[int], 
                               risk_scores: np.ndarray, 
                               method: str) -> Optional[Tuple]:
        """
        [v5.0+] 熔断恢复：逐步减少客户端直到不触发熔断
        
        策略：只保留风险最低的子集进行聚合
        
        Returns:
            (updates, cids, risk_scores) 或 None（无法恢复）
        """
        order = np.argsort(risk_scores)  # 低风险在前
        
        # 逐步只保留更"干净"的子集
        for keep_ratio in [0.6, 0.5, 0.4, 0.3, 0.2]:
            k = max(2, int(len(updates) * keep_ratio))
            idx = order[:k]
            
            sub_updates = [updates[i] for i in idx]
            sub_cids = [cids[i] for i in idx]
            sub_risk = risk_scores[idx]
            
            # 检查子集是否还会触发熔断
            if not self._check_meltdown(sub_updates, sub_risk, method):
                return sub_updates, sub_cids, sub_risk
        
        # 最后尝试：只用风险最低的 2 个
        if len(updates) >= 2:
            idx = order[:2]
            sub_updates = [updates[i] for i in idx]
            sub_cids = [cids[i] for i in idx]
            sub_risk = risk_scores[idx]
            
            if not self._check_meltdown(sub_updates, sub_risk, method):
                return sub_updates, sub_cids, sub_risk
        
        return None
    
    def _apply_update_to_model(self, model, update: np.ndarray):
        """应用更新到指定模型"""
        current = torch.cat([p.data.view(-1) for p in model.parameters()]).cpu().numpy()
        new_params = current + update
        
        idx = 0
        state_dict = {}
        
        for name, param in model.named_parameters():
            size = param.numel()
            state_dict[name] = torch.tensor(
                new_params[idx:idx + size].reshape(param.shape),
                dtype=param.dtype,
                device=self.device
            )
            idx += size
        
        for name, buf in model.named_buffers():
            state_dict[name] = buf.clone().to(self.device)
        
        model.load_state_dict(state_dict)
    
    def _evaluate_model(self, model) -> float:
        """快速评估模型"""
        model.eval()
        correct, total = 0, 0
        
        with torch.no_grad():
            for x, y in self.testloader:
                x, y = x.to(self.device), y.to(self.device)
                outputs = model(x)
                predictions = torch.argmax(outputs, dim=1)
                correct += (predictions == y).sum().item()
                total += y.size(0)
                
                # 快速评估：只用前几个 batch
                if total >= 500:
                    break
        
        return correct / total if total > 0 else 0.0
    
    def _apply_update(self, update: np.ndarray):
        current = torch.cat([p.data.view(-1) for p in self.model.parameters()]).cpu().numpy()
        new_params = current + update
        
        update_norm = np.linalg.norm(update)
        print(f"  [SERVER] Applying update: norm={update_norm:.6f}")
        
        idx = 0
        state_dict = {}
        
        for name, param in self.model.named_parameters():
            size = param.numel()
            state_dict[name] = torch.tensor(
                new_params[idx:idx + size].reshape(param.shape),
                dtype=param.dtype,
                device=self.device
            )
            idx += size
        
        for name, buf in self.model.named_buffers():
            state_dict[name] = buf.clone().to(self.device)
        
        self.model.load_state_dict(state_dict)
    
    def evaluate(self, testloader: DataLoader) -> Dict:
        self.model.eval()
        correct, total = 0, 0
        
        with torch.no_grad():
            for x, y in testloader:
                x, y = x.to(self.device), y.to(self.device)
                outputs = self.model(x)
                predictions = torch.argmax(outputs, dim=1)
                correct += (predictions == y).sum().item()
                total += y.size(0)
        
        accuracy = correct / total if total > 0 else 0.0
        self.accuracy_history.append(accuracy)
        
        return {'accuracy': accuracy}
    
    def evaluate_backdoor(self, testloader: DataLoader, trigger_size: int = 3, target_label: int = 0) -> Dict:
        self.model.eval()
        correct, total = 0, 0
        
        with torch.no_grad():
            for x, y in testloader:
                mask = y != target_label
                if mask.sum() == 0:
                    continue
                
                x_filtered = x[mask].clone()
                x_filtered[:, :, -trigger_size:, -trigger_size:] = 1.0
                
                x_filtered = x_filtered.to(self.device)
                outputs = self.model(x_filtered)
                predictions = torch.argmax(outputs, dim=1)
                
                correct += (predictions == target_label).sum().item()
                total += x_filtered.size(0)
        
        return {'asr': correct / total if total > 0 else 0.0}
    
    def reset_detector(self):
        if self.layerwise_spectral_detector:
            self.layerwise_spectral_detector.reset()
        self.client_risk.clear()
        
        # [v5.0+] 重置性能验证器
        if self.performance_validator is not None:
            self.performance_validator.reset()
