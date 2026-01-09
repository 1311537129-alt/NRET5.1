"""性能验证器模块 (v5.1 - Plan C+ 实现)

实现方案 C+ 的核心改进：
1. learning_score 软分体系（替代硬剔除）
2. 多证据融合（至少两条证据一致）
3. 连续 2-3 轮才硬剔除

关键设计原则：
1. 性能验证只用于：选可信锚点 + 调整聚合权重
2. 不直接用 performance_delta < -thr 判 is_anomaly=True
3. 单个 update 评估必须缩放（避免误杀诚实节点）
4. [v5.1] 添加 learning_score 体系 + 连续轮次追踪

使用场景：
- 当恶意客户端超过 50% 时帮助聚合不崩溃
- 为软聚合提供额外的风险信号
"""
import numpy as np
import torch
import torch.nn as nn
import copy
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


def sigmoid(x: float) -> float:
    """Sigmoid 函数"""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def robust_normalize(values: np.ndarray) -> np.ndarray:
    """
    使用 median/MAD 进行鲁棒标准化
    比 mean/std 更抗离群值
    """
    if len(values) == 0:
        return np.array([])
    
    median = np.median(values)
    mad = np.median(np.abs(values - median)) + 1e-10
    
    return (values - median) / (1.4826 * mad)


class PerformanceValidator:
    """
    性能验证器 (v5.1 - Plan C+)
    
    功能：
    - 评估单个客户端更新对模型性能的影响
    - 支持梯度对齐度检测
    - 生成 learning_score 用于聚合权重调整
    - [v5.1] 连续轮次追踪，支持"连续 N 轮才硬剔除"
    - [v5.1] 多证据融合，输出 risk 分数
    
    重要：不直接判定 is_anomaly，只提供分数供软聚合使用
    """
    
    def __init__(self,
                 validation_loader,
                 device: str = 'cuda',
                 performance_threshold: float = 0.03,
                 gradient_alignment_weight: float = 0.3,
                 fast_eval_samples: int = 1000,
                 # [v5.1] Plan C+ 参数
                 consecutive_threshold: int = 2,  # 连续 N 轮高风险才硬剔除
                 hard_elimination_risk: float = 0.9,  # 硬剔除的风险阈值
                 anchor_stability_rounds: int = 3):  # 锚点稳定性要求轮数
        """
        Args:
            validation_loader: 验证数据加载器
            device: 计算设备
            performance_threshold: 性能下降阈值（超过此值认为有害）
            gradient_alignment_weight: 梯度对齐度权重
            fast_eval_samples: 快速评估使用的样本数
            consecutive_threshold: 连续高风险轮数阈值
            hard_elimination_risk: 硬剔除风险阈值
            anchor_stability_rounds: 锚点稳定性轮数要求
        """
        self.validation_loader = validation_loader
        self.device = device
        self.performance_threshold = performance_threshold
        self.gradient_alignment_weight = gradient_alignment_weight
        self.fast_eval_samples = fast_eval_samples
        
        # [v5.1] Plan C+ 参数
        self.consecutive_threshold = consecutive_threshold
        self.hard_elimination_risk = hard_elimination_risk
        self.anchor_stability_rounds = anchor_stability_rounds
        
        # 缓存基准
        self.baseline_accuracy = None
        self.baseline_gradient = None
        
        # 历史追踪
        self.performance_history = defaultdict(list)
        
        # [v5.1] 连续轮次追踪
        self.consecutive_high_risk = defaultdict(int)  # {cid: consecutive_rounds}
        self.risk_history = defaultdict(list)  # {cid: [risks]}
        
        # [v5.1] 锚点投票追踪（跨轮稳定）
        self.anchor_votes = defaultdict(int)  # {cid: vote_count}
        self.last_round_anchors = set()
        
        # [v5.1] 学习轨迹缓存（用于 h_trend 计算）
        self.h_trend_history = defaultdict(list)
        self.entropy_growth_history = defaultdict(list)
        
        print(f"  [PERF-VALIDATOR] v5.1 Plan C+ initialized")
        print(f"    threshold={performance_threshold}, consecutive={consecutive_threshold}")
    
    def get_baseline_accuracy(self, model) -> float:
        """获取当前模型的基准准确率"""
        if self.baseline_accuracy is not None:
            return self.baseline_accuracy
        
        self.baseline_accuracy = self._evaluate_model(model)
        return self.baseline_accuracy
    
    def update_baseline(self, model):
        """更新基准"""
        self.baseline_accuracy = self._evaluate_model(model)
        self.baseline_gradient = None  # 重置梯度缓存
    
    def _evaluate_model(self, model, max_samples: int = None) -> float:
        """快速评估模型准确率"""
        model.eval()
        correct, total = 0, 0
        max_samples = max_samples or self.fast_eval_samples
        
        with torch.no_grad():
            for x, y in self.validation_loader:
                x, y = x.to(self.device), y.to(self.device)
                outputs = model(x)
                predictions = torch.argmax(outputs, dim=1)
                correct += (predictions == y).sum().item()
                total += y.size(0)
                
                if total >= max_samples:
                    break
        
        return correct / total if total > 0 else 0.0
    
    def _apply_update(self, model, update: np.ndarray, scale: float = 1.0):
        """应用更新到模型"""
        idx = 0
        with torch.no_grad():
            for param in model.parameters():
                size = param.numel()
                delta = torch.tensor(
                    update[idx:idx+size].reshape(param.shape),
                    device=param.device, 
                    dtype=param.dtype
                )
                param.add_(delta * scale)
                idx += size
    
    def evaluate_single_update(self, model, update: np.ndarray, 
                               base_accuracy: float = None,
                               scale: float = 1.0) -> Dict:
        """
        评估单个更新的性能影响
        
        Args:
            model: 当前全局模型
            update: 客户端更新向量
            base_accuracy: 基准准确率（如果为 None 则计算）
            scale: 更新缩放因子（重要！防止误杀）
        
        Returns:
            {
                'accuracy_after': float,
                'performance_delta': float,
                'is_harmful': bool,
                'combined_score': float,
            }
        """
        temp_model = copy.deepcopy(model)
        
        if base_accuracy is None:
            base_accuracy = self._evaluate_model(temp_model)
        
        self._apply_update(temp_model, update, scale=scale)
        accuracy_after = self._evaluate_model(temp_model)
        
        performance_delta = accuracy_after - base_accuracy
        is_harmful = performance_delta < -self.performance_threshold
        
        normalized_delta = np.clip(performance_delta + 0.1, -0.5, 0.5)
        combined_score = (normalized_delta + 0.5) / 1.0
        combined_score = np.clip(combined_score, 0.0, 1.0)
        
        return {
            'accuracy_after': accuracy_after,
            'performance_delta': performance_delta,
            'is_harmful': is_harmful,
            'combined_score': float(combined_score),
        }
    
    def compute_gradient_alignment(self, model, update: np.ndarray,
                                   loss_fn = None) -> float:
        """计算更新与"正确"梯度方向的对齐度"""
        if self.baseline_gradient is None:
            self.baseline_gradient = self._compute_validation_gradient(model, loss_fn)
        
        if self.baseline_gradient is None:
            return 0.5
        
        baseline_norm = np.linalg.norm(self.baseline_gradient)
        update_norm = np.linalg.norm(update)
        
        if baseline_norm < 1e-8 or update_norm < 1e-8:
            return 0.5
        
        alignment = np.dot(self.baseline_gradient, update) / (baseline_norm * update_norm)
        return float(alignment)
    
    def _compute_validation_gradient(self, model, loss_fn = None) -> Optional[np.ndarray]:
        """计算验证集上的平均梯度"""
        model.train()
        
        if loss_fn is None:
            loss_fn = nn.CrossEntropyLoss()
        
        total_gradient = None
        n_batches = 0
        max_batches = 5
        
        for x, y in self.validation_loader:
            x, y = x.to(self.device), y.to(self.device)
            
            model.zero_grad()
            outputs = model(x)
            loss = loss_fn(outputs, y)
            loss.backward()
            
            batch_grad = []
            for param in model.parameters():
                if param.grad is not None:
                    batch_grad.append(param.grad.data.view(-1).cpu().numpy())
            
            if batch_grad:
                batch_grad = np.concatenate(batch_grad)
                if total_gradient is None:
                    total_gradient = batch_grad
                else:
                    total_gradient += batch_grad
            
            n_batches += 1
            if n_batches >= max_batches:
                break
        
        model.eval()
        
        if total_gradient is not None and n_batches > 0:
            return total_gradient / n_batches
        return None
    
    def compute_learning_score(self, 
                               h_trend: float,
                               entropy_growth: float,
                               alignment: float,
                               perf_delta: float,
                               weights: Tuple[float, float, float, float] = (0.3, 0.2, 0.25, 0.25)
                               ) -> Tuple[float, float]:
        """
        [v5.1 Plan C+] 计算 learning_score 和 risk
        
        使用多证据软融合：
        - h_trend: 熵趋势（负值=学习中，正值=异常）
        - entropy_growth: 熵增长（正值=正常学习，负值=异常）
        - alignment: 梯度对齐度（[-1, 1]，正值=正常）
        - perf_delta: 性能变化（正值=有益，负值=有害）
        
        Returns:
            (learning_score, risk): 都在 [0, 1] 范围
        """
        a, b, c, d = weights
        
        # 各个证据的"负面"信号：
        # h_trend: 正值（熵增）是负面
        # entropy_growth: 负值（熵减慢）是负面
        # alignment: 负值是负面
        # perf_delta: 负值是负面
        
        # 构造 z-score 风格的综合分数
        z = (
            a * max(h_trend, 0) +          # h_trend 正值加分（风险）
            b * max(-entropy_growth, 0) +   # entropy_growth 负值加分（风险）
            c * max(-alignment, 0) +        # alignment 负值加分（风险）
            d * max(-perf_delta * 10, 0)    # perf_delta 负值加分（风险），放大 10 倍
        )
        
        # 使用 sigmoid 映射到 [0, 1]
        risk = sigmoid(z * 3 - 1)  # 调整偏移让正常值在 0.3 左右
        learning_score = 1.0 - risk
        
        return float(learning_score), float(risk)
    
    def validate_all_clients_v51(self, model, results: List[Dict],
                                  base_accuracy: float = None) -> Dict:
        """
        [v5.1 Plan C+] 验证所有客户端的更新（增强版）
        
        增加的功能：
        - learning_score 计算
        - 连续轮次追踪
        - 多证据融合
        
        Args:
            model: 当前全局模型
            results: 客户端结果列表
            base_accuracy: 基准准确率
        
        Returns:
            {
                'client_ids': List[int],
                'performance_risks': np.ndarray,
                'learning_scores': np.ndarray,
                'should_eliminate': np.ndarray,  # 是否应该硬剔除
                'details': List[Dict],
            }
        """
        n_clients = len(results)
        if n_clients == 0:
            return {
                'client_ids': [],
                'performance_risks': np.array([]),
                'learning_scores': np.array([]),
                'should_eliminate': np.array([], dtype=bool),
                'details': []
            }
        
        scale = 1.0 / n_clients
        
        if base_accuracy is None:
            base_accuracy = self._evaluate_model(model)
        
        client_ids = []
        performance_risks = []
        learning_scores = []
        should_eliminate = []
        details = []
        
        # 批量收集证据
        all_h_trends = []
        all_entropy_growths = []
        all_alignments = []
        all_perf_deltas = []
        
        for r in results:
            cid = r.get('client_id', -1)
            update = r.get('update', None)
            
            # 从 nret_seq 提取 h_trend 和 entropy_growth
            h_trend = r.get('h_trend', 0.0)
            entropy_growth = r.get('entropy_growth', 0.0)
            
            # 备用：从 raw_fingerprint 获取
            raw_fp = r.get('raw_fingerprint', None)
            if raw_fp is not None and len(raw_fp) >= 6:
                if h_trend == 0.0:
                    h_trend = raw_fp[4]  # index 4 = h_trend
                if entropy_growth == 0.0:
                    entropy_growth = raw_fp[5]  # index 5 = entropy_growth
            
            all_h_trends.append(h_trend)
            all_entropy_growths.append(entropy_growth)
            
            if update is None:
                all_alignments.append(0.0)
                all_perf_deltas.append(0.0)
                client_ids.append(cid)
                continue
            
            # 评估单个更新
            eval_result = self.evaluate_single_update(
                model, update, base_accuracy, scale=scale
            )
            
            # 计算梯度对齐度
            alignment = self.compute_gradient_alignment(model, update)
            
            all_alignments.append(alignment)
            all_perf_deltas.append(eval_result['performance_delta'])
            client_ids.append(cid)
        
        # 鲁棒标准化各个证据
        h_trend_z = robust_normalize(np.array(all_h_trends))
        entropy_z = robust_normalize(np.array(all_entropy_growths))
        alignment_arr = np.array(all_alignments)
        perf_delta_arr = np.array(all_perf_deltas)
        
        # 计算每个客户端的 learning_score 和 risk
        for i, cid in enumerate(client_ids):
            h_trend = all_h_trends[i]
            entropy_growth = all_entropy_growths[i]
            alignment = alignment_arr[i]
            perf_delta = perf_delta_arr[i]
            
            learning_score, risk = self.compute_learning_score(
                h_trend, entropy_growth, alignment, perf_delta
            )
            
            # [v5.1] 更新连续轮次追踪
            if risk > self.hard_elimination_risk:
                self.consecutive_high_risk[cid] += 1
            else:
                # 快速衰减（不是直接清零）
                self.consecutive_high_risk[cid] = max(0, self.consecutive_high_risk[cid] - 1)
            
            # [v5.1] 判断是否应该硬剔除
            should_elim = (
                risk > self.hard_elimination_risk and
                self.consecutive_high_risk[cid] >= self.consecutive_threshold and
                alignment < 0  # 额外要求：梯度方向相反
            )
            
            # 更新历史
            self.risk_history[cid].append(risk)
            if len(self.risk_history[cid]) > 10:
                self.risk_history[cid].pop(0)
            
            self.h_trend_history[cid].append(h_trend)
            self.entropy_growth_history[cid].append(entropy_growth)
            
            performance_risks.append(risk)
            learning_scores.append(learning_score)
            should_eliminate.append(should_elim)
            
            details.append({
                'h_trend': h_trend,
                'entropy_growth': entropy_growth,
                'alignment': alignment,
                'perf_delta': perf_delta,
                'learning_score': learning_score,
                'risk': risk,
                'consecutive_high_risk': self.consecutive_high_risk[cid],
                'should_eliminate': should_elim
            })
        
        return {
            'client_ids': client_ids,
            'performance_risks': np.array(performance_risks),
            'learning_scores': np.array(learning_scores),
            'should_eliminate': np.array(should_eliminate, dtype=bool),
            'details': details
        }
    
    def validate_all_clients(self, model, results: List[Dict],
                            base_accuracy: float = None) -> Dict:
        """
        验证所有客户端的更新（兼容旧接口）
        
        内部调用 v5.1 增强版本
        """
        v51_result = self.validate_all_clients_v51(model, results, base_accuracy)
        
        # 转换为旧接口格式
        return {
            'client_ids': v51_result['client_ids'],
            'performance_risks': v51_result['performance_risks'],
            'details': v51_result['details']
        }
    
    def get_trusted_anchors(self, model, results: List[Dict],
                           top_k: int = 2) -> List[int]:
        """
        获取最可信的锚点客户端
        
        [v5.1] 增加跨轮稳定性要求
        
        Args:
            model: 当前模型
            results: 客户端结果
            top_k: 返回前 k 个最可信的
        
        Returns:
            可信客户端 ID 列表
        """
        validation = self.validate_all_clients_v51(model, results)
        
        if len(validation['client_ids']) == 0:
            return []
        
        # 按风险排序（低风险在前）
        indices = np.argsort(validation['performance_risks'])
        
        # 本轮候选锚点
        current_candidates = set(validation['client_ids'][i] for i in indices[:top_k * 2])
        
        # [v5.1] 更新锚点投票
        for cid in current_candidates:
            self.anchor_votes[cid] += 1
        
        # 衰减没被选中的
        for cid in list(self.anchor_votes.keys()):
            if cid not in current_candidates:
                self.anchor_votes[cid] = max(0, self.anchor_votes[cid] - 1)
        
        # [v5.1] 只返回跨轮稳定的锚点
        stable_anchors = [
            cid for cid in current_candidates
            if self.anchor_votes[cid] >= min(self.anchor_stability_rounds, 2)
        ]
        
        # 如果稳定锚点不够，允许部分新锚点
        if len(stable_anchors) < top_k:
            # 补充一些低风险的新锚点
            for i in indices[:top_k]:
                cid = validation['client_ids'][i]
                if cid not in stable_anchors and len(stable_anchors) < top_k:
                    stable_anchors.append(cid)
        
        return stable_anchors[:top_k]
    
    def get_elimination_candidates(self, results: List[Dict], model) -> List[int]:
        """
        [v5.1] 获取应该被硬剔除的客户端
        
        基于 Plan C+ 的"连续 N 轮 + 多证据"规则
        """
        validation = self.validate_all_clients_v51(model, results)
        
        return [
            cid for cid, should_elim in zip(
                validation['client_ids'], 
                validation['should_eliminate']
            ) if should_elim
        ]
    
    def reset(self):
        """重置状态"""
        self.baseline_accuracy = None
        self.baseline_gradient = None
        self.performance_history.clear()
        self.consecutive_high_risk.clear()
        self.risk_history.clear()
        self.anchor_votes.clear()
        self.h_trend_history.clear()
        self.entropy_growth_history.clear()
