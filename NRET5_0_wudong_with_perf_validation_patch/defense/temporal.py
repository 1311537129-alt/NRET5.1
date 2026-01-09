"""
时序一致性检测模块 (v4.4)
专门对付 Real Replay 攻击

核心原理:
- 诚实 SGD: Cos(Δw^(t), Δw^(t-1)) ≈ 0 (SGD随机性导致方向变化)
- 重放攻击: Cos(Δw^(t), Δw^(t-1)) ≈ 1.0 (完全相同的更新)

v4.4 更新: 提高阈值降低误报
"""
import numpy as np
from typing import Dict, List, Optional
from collections import defaultdict


class TemporalDetector:
    """
    时序一致性检测器
    通过比较连续轮次的更新来检测重放攻击
    """
    
    def __init__(self, similarity_threshold: float = 0.99, history_length: int = 3):
        """
        Args:
            similarity_threshold: 余弦相似度阈值 (超过则判定为重放)
                                  [v4.4] 从 0.95 提高到 0.99
            history_length: 历史记录长度
        """
        self.similarity_threshold = similarity_threshold
        self.history_length = history_length
        
        # 客户端历史更新: {client_id: [update_t-2, update_t-1, update_t]}
        self.client_history: Dict[int, List[np.ndarray]] = defaultdict(list)
        
        # 客户端时序异常分数累积
        self.client_temporal_scores: Dict[int, float] = defaultdict(float)
    
    def update_history(self, client_id: int, update: np.ndarray):
        """
        更新客户端历史
        
        Args:
            client_id: 客户端ID
            update: 当前轮次的更新
        """
        history = self.client_history[client_id]
        history.append(update.copy())
        
        # 保持固定长度
        if len(history) > self.history_length:
            history.pop(0)
    
    def compute_cosine_similarity(self, u1: np.ndarray, u2: np.ndarray) -> float:
        """计算余弦相似度"""
        norm1 = np.linalg.norm(u1)
        norm2 = np.linalg.norm(u2)
        
        if norm1 < 1e-10 or norm2 < 1e-10:
            return 0.0
        
        return float(np.dot(u1, u2) / (norm1 * norm2))
    
    def detect(self, results: List[Dict]) -> Dict:
        """
        检测时序异常 (重放攻击)
        
        Args:
            results: 当前轮次的客户端结果列表
        
        Returns:
            检测结果字典
        """
        detection = {
            'replay_suspects': [],
            'temporal_scores': {},
            'similarities': {}
        }
        
        for r in results:
            cid = r['client_id']
            current_update = r.get('update')
            
            if current_update is None:
                continue
            
            history = self.client_history[cid]
            
            # 至少需要一轮历史才能检测
            if len(history) >= 1:
                prev_update = history[-1]
                similarity = self.compute_cosine_similarity(current_update, prev_update)
                
                detection['similarities'][cid] = similarity
                
                # === 核心检测逻辑 [v4.4] 更严格 ===
                if similarity > self.similarity_threshold:
                    # 高相似度 = 疑似重放
                    score = (similarity - self.similarity_threshold) / (1.0 - self.similarity_threshold)
                    score = min(score * 0.5, 0.5)  # [v4.4] 降低最高贡献从 0.6 到 0.5
                    
                    # 累积时序异常分数
                    self.client_temporal_scores[cid] = (
                        0.7 * self.client_temporal_scores[cid] + 0.3 * score
                    )
                    
                    # [v4.4] 只有 similarity > 0.999 才判定为重放
                    if similarity > 0.999:
                        detection['replay_suspects'].append(cid)
                        score = 0.5
                else:
                    # 正常更新，衰减累积分数
                    self.client_temporal_scores[cid] *= 0.8
                    score = 0.0
                
                detection['temporal_scores'][cid] = score
            else:
                detection['temporal_scores'][cid] = 0.0
            
            # 更新历史
            self.update_history(cid, current_update)
        
        return detection
    
    def get_accumulated_score(self, client_id: int) -> float:
        """获取客户端的累积时序异常分数"""
        return self.client_temporal_scores.get(client_id, 0.0)
    
    def reset_history(self):
        """重置所有历史记录"""
        self.client_history.clear()
        self.client_temporal_scores.clear()
