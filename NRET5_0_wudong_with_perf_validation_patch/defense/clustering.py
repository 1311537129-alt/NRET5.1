"""
NRET 指纹聚类模块 (v5.1)
支持多种距离度量，包括 DTW 用于时序数据

v5.1 关键修复:
- [BUG FIX] 当 metric != 'euclidean' 时，自动切换到 agglomerative 聚类
  (此前 wasserstein 传入 kmeans 时被忽略，导致距离度量完全无效)
- 新增 cohesion_scores() 用于计算簇内聚度
- 优化 trajectory 距离用于短序列
"""
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from typing import Dict, List, Optional, Tuple
from scipy.spatial.distance import cdist


class REFClustering:
    """
    NRET 指纹聚类器
    支持多种距离度量：Wasserstein, DTW, Euclidean, Trajectory
    """
    
    @staticmethod
    def cluster(fingerprints: np.ndarray, 
                method: str = 'kmeans', 
                n_clusters: int = 2,
                metric: str = 'wasserstein',
                data_type: str = 'image') -> Dict:
        """
        对指纹进行聚类
        
        Args:
            fingerprints: 指纹矩阵 (n_clients, fingerprint_dim)
            method: 聚类方法 ('kmeans', 'agglomerative')
            n_clusters: 簇数量
            metric: 距离度量 ('euclidean', 'wasserstein', 'dtw', 'trajectory')
            data_type: 数据类型 ('image', 'timeseries', 'eeg')
                       - 'image': 使用 wasserstein (默认，适合 CIFAR-10)
                       - 'timeseries'/'eeg': 使用 dtw (适合 Sleep-EDF)
        
        Returns:
            聚类结果字典
        """
        n = len(fingerprints)
        fps = np.array(fingerprints)
        
        if n < n_clusters:
            return {
                'labels': np.zeros(n, dtype=int),
                'centers': {0: np.mean(fps, axis=0)},
                'distances_to_center': np.zeros(n),
                'cohesion_scores': {0: 0.0}
            }
        
        # 根据数据类型自动选择最优度量
        if metric == 'auto':
            metric = 'dtw' if data_type in ['timeseries', 'eeg'] else 'wasserstein'
        
        # 计算距离矩阵
        if metric == 'dtw':
            dm = REFClustering._compute_dtw_matrix(fps)
        elif metric == 'trajectory':
            dm = REFClustering._compute_trajectory_matrix(fps)
        elif metric == 'wasserstein':
            dm = REFClustering._compute_wasserstein_matrix(fps)
        else:  # euclidean
            dm = cdist(fps, fps, metric='euclidean')
        
        # [v5.1 BUG FIX] 关键修复：非 euclidean 度量必须使用层次聚类
        # 此前 wasserstein 传入 kmeans 时距离矩阵根本不会被使用！
        use_agglomerative = (
            method == 'agglomerative' or 
            metric in ['dtw', 'trajectory', 'wasserstein']  # 新增 wasserstein
        )
        
        if use_agglomerative:
            # 使用预计算的距离矩阵进行层次聚类
            labels = AgglomerativeClustering(
                n_clusters=n_clusters, 
                metric='precomputed', 
                linkage='average'
            ).fit_predict(dm)
        else:
            # 仅 euclidean 才使用 K-means（在原始向量空间）
            labels = KMeans(
                n_clusters=n_clusters, 
                random_state=42, 
                n_init=10
            ).fit_predict(fps)
        
        # 计算簇中心
        centers = {}
        for label in np.unique(labels):
            if label >= 0:
                mask = labels == label
                centers[label] = np.mean(fps[mask], axis=0)
        
        # 计算每个点到其簇中心的距离
        distances = np.zeros(n)
        for i in range(n):
            if labels[i] >= 0 and labels[i] in centers:
                if metric == 'dtw':
                    distances[i] = REFClustering.compute_dtw_distance(fps[i], centers[labels[i]])
                elif metric == 'trajectory':
                    distances[i] = REFClustering._trajectory_distance(fps[i], centers[labels[i]])
                elif metric == 'wasserstein':
                    distances[i] = REFClustering.compute_wasserstein_distance(fps[i], centers[labels[i]])
                else:
                    distances[i] = np.linalg.norm(fps[i] - centers[labels[i]])
        
        # [v5.1 新增] 计算每个簇的内聚度
        cohesion_scores = REFClustering.compute_cohesion_scores(fps, labels, dm)
        
        return {
            'labels': labels,
            'centers': centers,
            'distances_to_center': distances,
            'metric_used': metric,
            'cohesion_scores': cohesion_scores,
            'distance_matrix': dm  # 保存供后续分析
        }
    
    @staticmethod
    def compute_cohesion_scores(fingerprints: np.ndarray, labels: np.ndarray, 
                                 distance_matrix: np.ndarray) -> Dict[int, float]:
        """
        [v5.1 新增] 计算每个簇的内聚度分数
        
        内聚度 = 簇内点到簇中心的平均距离的倒数
        值越高表示簇越紧凑（更可能是良性簇）
        
        Returns:
            {label: cohesion_score} 字典
        """
        cohesion = {}
        unique_labels = np.unique(labels)
        
        for label in unique_labels:
            if label < 0:
                continue
            
            mask = labels == label
            indices = np.where(mask)[0]
            
            if len(indices) <= 1:
                cohesion[label] = 0.0
                continue
            
            # 计算簇内平均距离
            intra_distances = []
            for i in indices:
                for j in indices:
                    if i < j:
                        intra_distances.append(distance_matrix[i, j])
            
            if intra_distances:
                avg_intra_dist = np.mean(intra_distances)
                # 内聚度 = 1 / (1 + avg_dist)，值在 (0, 1] 范围
                cohesion[label] = 1.0 / (1.0 + avg_intra_dist)
            else:
                cohesion[label] = 1.0
        
        return cohesion
    
    # ==================== DTW 距离 ====================
    
    @staticmethod
    def compute_dtw_distance(seq1: np.ndarray, seq2: np.ndarray, 
                              window: Optional[int] = None) -> float:
        """
        计算两个序列的 DTW 距离（简化版，无需外部库）
        
        DTW 的优势：
        - 允许时间轴上的伸缩，识别"形状"而非精确对齐
        - 能区分"下降趋势"和"平稳/震荡"模式
        
        Args:
            seq1: 序列1
            seq2: 序列2
            window: Sakoe-Chiba 窗口大小（限制规整路径，加速计算）
        
        Returns:
            DTW 距离
        """
        n, m = len(seq1), len(seq2)
        
        if window is None:
            window = max(n, m)  # 无限制
        
        # 初始化 DTW 矩阵
        dtw = np.full((n + 1, m + 1), np.inf)
        dtw[0, 0] = 0
        
        # 填充矩阵
        for i in range(1, n + 1):
            # Sakoe-Chiba 窗口约束
            j_start = max(1, i - window)
            j_end = min(m + 1, i + window + 1)
            
            for j in range(j_start, j_end):
                cost = abs(seq1[i - 1] - seq2[j - 1])
                dtw[i, j] = cost + min(
                    dtw[i - 1, j],      # 插入
                    dtw[i, j - 1],      # 删除
                    dtw[i - 1, j - 1]   # 匹配
                )
        
        return dtw[n, m]
    
    @staticmethod
    def _compute_dtw_matrix(fingerprints: np.ndarray) -> np.ndarray:
        """计算 DTW 距离矩阵"""
        n = len(fingerprints)
        dm = np.zeros((n, n))
        
        # 使用窗口加速（序列长度的 20%）
        fp_len = len(fingerprints[0]) if len(fingerprints) > 0 else 1
        window = max(3, fp_len // 5)
        
        for i in range(n):
            for j in range(i + 1, n):
                d = REFClustering.compute_dtw_distance(
                    fingerprints[i], fingerprints[j], window=window
                )
                dm[i, j] = dm[j, i] = d
        
        return dm
    
    # ==================== 轨迹特征距离 ====================
    
    @staticmethod
    def _trajectory_distance(fp1: np.ndarray, fp2: np.ndarray) -> float:
        """
        轨迹特征距离：结合形状和统计特征
        
        提取的特征：
        1. 趋势（线性拟合斜率）
        2. 曲率（二阶差分的方差）
        3. 收敛速度（前半 vs 后半的比值）
        4. 震荡程度（差分的绝对值均值）
        
        Args:
            fp1, fp2: 两个指纹序列
        
        Returns:
            轨迹特征距离
        """
        feat1 = REFClustering._extract_trajectory_features(fp1)
        feat2 = REFClustering._extract_trajectory_features(fp2)
        
        return np.linalg.norm(feat1 - feat2)
    
    @staticmethod
    def _extract_trajectory_features(seq: np.ndarray) -> np.ndarray:
        """
        从序列中提取轨迹特征
        
        特征设计原理：
        - 诚实客户端：熵值应该逐渐下降（学习），有明显的收敛趋势
        - Deceptive 攻击：假数据训练，熵值可能平稳或无规律波动
        
        Returns:
            特征向量 [trend, curvature, convergence_ratio, oscillation, range]
        """
        n = len(seq)
        if n < 3:
            return np.zeros(5)
        
        # 1. 趋势（线性回归斜率）
        x = np.arange(n)
        slope = np.polyfit(x, seq, 1)[0]
        
        # 2. 曲率（二阶差分的方差）
        if n >= 3:
            second_diff = np.diff(seq, n=2)
            curvature = np.var(second_diff)
        else:
            curvature = 0.0
        
        # 3. 收敛速度（前半 vs 后半均值的变化）
        mid = n // 2
        first_half_mean = np.mean(seq[:mid]) if mid > 0 else seq[0]
        second_half_mean = np.mean(seq[mid:])
        convergence_ratio = (first_half_mean - second_half_mean) / (first_half_mean + 1e-10)
        
        # 4. 震荡程度（差分绝对值的均值）
        oscillation = np.mean(np.abs(np.diff(seq)))
        
        # 5. 范围（最大值 - 最小值）
        value_range = np.max(seq) - np.min(seq)
        
        return np.array([slope, curvature, convergence_ratio, oscillation, value_range])
    
    @staticmethod
    def _compute_trajectory_matrix(fingerprints: np.ndarray) -> np.ndarray:
        """计算轨迹特征距离矩阵"""
        n = len(fingerprints)
        
        # 先提取所有特征
        features = np.array([
            REFClustering._extract_trajectory_features(fp) 
            for fp in fingerprints
        ])
        
        # 标准化特征
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0) + 1e-10
        features_normalized = (features - mean) / std
        
        # 计算欧氏距离矩阵
        return cdist(features_normalized, features_normalized, metric='euclidean')
    
    # ==================== Wasserstein 距离（原版） ====================
    
    @staticmethod
    def compute_wasserstein_distance(fp1: np.ndarray, fp2: np.ndarray) -> float:
        """
        计算 Wasserstein-1 距离（排序后的 L1 距离）
        
        注意：排序会破坏时序信息，适合图像数据，不适合 EEG
        """
        return float(np.sum(np.abs(np.sort(fp1) - np.sort(fp2))))
    
    @staticmethod
    def _compute_wasserstein_matrix(fingerprints: np.ndarray) -> np.ndarray:
        """计算 Wasserstein 距离矩阵"""
        n = len(fingerprints)
        dm = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i + 1, n):
                d = REFClustering.compute_wasserstein_distance(
                    fingerprints[i], fingerprints[j]
                )
                dm[i, j] = dm[j, i] = d
        
        return dm


# ==================== 分段比较法（折中方案） ====================

class SegmentedComparator:
    """
    分段比较器：不使用完整 DTW，但保留轨迹信息
    
    将序列分成若干段，比较每段的统计特征
    这是 DTW 和纯统计方法之间的折中
    """
    
    def __init__(self, n_segments: int = 3):
        """
        Args:
            n_segments: 分段数量
        """
        self.n_segments = n_segments
    
    def compute_distance(self, seq1: np.ndarray, seq2: np.ndarray) -> float:
        """
        计算分段距离
        
        每段提取：均值、斜率、方差
        然后比较对应段的特征
        """
        feat1 = self._extract_segment_features(seq1)
        feat2 = self._extract_segment_features(seq2)
        
        return np.linalg.norm(feat1 - feat2)
    
    def _extract_segment_features(self, seq: np.ndarray) -> np.ndarray:
        """提取分段特征"""
        n = len(seq)
        segment_size = n // self.n_segments
        
        features = []
        for i in range(self.n_segments):
            start = i * segment_size
            end = (i + 1) * segment_size if i < self.n_segments - 1 else n
            segment = seq[start:end]
            
            if len(segment) > 1:
                # 每段提取：均值、斜率、方差
                mean = np.mean(segment)
                slope = np.polyfit(np.arange(len(segment)), segment, 1)[0]
                var = np.var(segment)
                features.extend([mean, slope, var])
            else:
                features.extend([segment[0], 0, 0])
        
        return np.array(features)


# ==================== 使用示例 ====================

def get_recommended_metric(data_type: str) -> str:
    """
    根据数据类型推荐距离度量
    
    Args:
        data_type: 'cifar10', 'imagenet', 'sleep_edf', 'eeg', 'timeseries'
    
    Returns:
        推荐的距离度量
    """
    image_types = ['cifar10', 'imagenet', 'mnist', 'image']
    timeseries_types = ['sleep_edf', 'eeg', 'ecg', 'timeseries', 'har']
    
    if data_type.lower() in image_types:
        return 'wasserstein'  # 图像数据：关注熵值分布
    elif data_type.lower() in timeseries_types:
        return 'trajectory'  # 时序数据：使用轨迹特征（比 DTW 更稳定）
    else:
        return 'trajectory'  # 未知类型：使用轨迹特征（最通用）
