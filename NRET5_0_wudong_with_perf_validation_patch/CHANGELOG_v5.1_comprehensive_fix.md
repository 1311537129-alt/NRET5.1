# CHANGELOG v5.1 - 全面修复与增强

## 概述

本版本基于分析文档中指出的问题，实现了以下三个优先级的修复和两个额外增益点：

- **优先级0**: 修复 wasserstein metric 在 kmeans 下无效的 bug
- **优先级1**: 完善锚点引导检测（避免 relativity trap + 内聚度回退）
- **优先级2**: 实现 trajectory/DTW 聚类（使用学习轨迹而非 6 维 summary）
- **优先级3**: 实现方案 C+（learning_score + 多证据 + 连续轮次）
- **额外增益4.1**: 聚类使用 raw_fingerprint（无 DP 噪声）
- **额外增益4.2**: 锚点跨轮稳定性要求

---

## 修改文件清单

### 1. `defense/clustering.py` - 聚类模块 (v5.1)

#### Bug 修复 (优先级0)
```python
# 之前：metric='wasserstein' 传入 kmeans 时被完全忽略
use_agglomerative = (
    method == 'agglomerative' or 
    metric in ['dtw', 'trajectory', 'wasserstein']  # 新增 wasserstein
)
```

**问题**: 当 `metric != 'euclidean'` 时，KMeans 聚类完全忽略了传入的 metric，导致：
- 聚类结果不稳定
- 恶意检测率波动大

**解决**: 非 euclidean metric 自动切换到 AgglomerativeClustering（使用预计算距离矩阵）

#### 新增功能
- `compute_cohesion_scores()`: 计算每个簇的内聚度分数
- 返回 `distance_matrix` 供后续分析
- 返回 `cohesion_scores` 用于无锚点时的良性簇判定

---

### 2. `defense/anomaly.py` - 异常检测模块 (v5.1)

#### 优先级1.1 修复：避免 relativity trap
```python
# 当使用 trusted anchors 时，跳过全局 median 距离检测
if fingerprints is not None and not use_trusted_anchor:
    # 原来的全局 median 逻辑...
```

**问题**: 即使有可信锚点，仍然使用全局中位数（可能被恶意多数定义）来加分，导致良性簇又被拉回可疑。

**解决**: 有 trusted anchors 时，完全跳过全局统计相关的加分逻辑。

#### 优先级1.2 修复：内聚度回退策略
```python
# 无 anchors 时，使用内聚度最强簇作为良性簇（而非最大簇）
if not use_trusted_anchor and cohesion_scores:
    best_cohesion_label = max(cohesion_scores, key=cohesion_scores.get)
    benign_label = best_cohesion_label
```

**问题**: 无锚点时，"最大簇=良性"在恶意占多数时会反向误判。

**解决**: 使用内聚度最高的簇作为良性簇（恶意客户端通常更分散）。

#### 新增：历史一致性调整
```python
def _get_history_adjustment(self, cid: int, current_label: int) -> float:
    # 如果客户端历史上一直在同一个簇，突然跳到另一个簇，增加可疑度
    # 如果客户端历史上一直在当前簇，减少可疑度
```

---

### 3. `defense/performance_validator.py` - 性能验证器 (v5.1 Plan C+)

#### 优先级3 实现：方案 C+

##### 3.1 learning_score 软分体系
```python
def compute_learning_score(self, h_trend, entropy_growth, alignment, perf_delta):
    """
    多证据软融合：
    - h_trend: 熵趋势（负值=正常学习）
    - entropy_growth: 熵增长（正值=正常学习）
    - alignment: 梯度对齐度（正值=正常）
    - perf_delta: 性能变化（正值=有益）
    
    Returns: (learning_score, risk)
    """
```

##### 3.2 连续轮次追踪
```python
# 只有连续 N 轮高风险才硬剔除
should_elim = (
    risk > self.hard_elimination_risk and
    self.consecutive_high_risk[cid] >= self.consecutive_threshold and
    alignment < 0  # 额外要求：梯度方向相反
)
```

##### 3.3 多证据融合
- 至少两条证据一致才标记为高风险
- 使用 robust_normalize (median/MAD) 避免离群值影响

#### 额外增益4.2：锚点跨轮稳定性
```python
def get_trusted_anchors(self, model, results, top_k=2):
    # 只返回连续 N 轮被选中的锚点
    stable_anchors = [
        cid for cid in current_candidates
        if self.anchor_votes[cid] >= self.anchor_stability_rounds
    ]
```

---

### 4. `experiments/runner.py` - 实验运行器 (v5.1)

#### 优先级2 + 优先级4.1：聚类指纹选择
```python
# [v5.1] 聚类指纹选择
use_trajectory = enable_layerwise or fl_cfg.dataset.lower() in ['sleep_edf', 'eeg', 'timeseries']

if use_trajectory and 'nret_seq' in r and len(r['nret_seq']) > 0:
    # 使用学习轨迹 (h_weighted 序列) 进行聚类
    h_seq = np.array([x['h_weighted'] for x in r['nret_seq']], dtype=np.float32)
    fingerprints.append(h_seq)
else:
    # 使用 raw_fingerprint，避免 DP 噪声干扰聚类
    fingerprints.append(r.get('raw_fingerprint', r['fingerprint']))
```

**优先级2**: 对于时序数据，使用 nret_seq 中的 h_weighted 序列（学习轨迹）而非 6 维 summary。

**优先级4.1**: 始终使用 raw_fingerprint（无 DP 噪声）进行聚类/检测。

---

### 5. `fl/server.py` - 服务器模块 (v5.1)

#### cluster_fingerprints 方法增强
```python
def cluster_fingerprints(self, fingerprints, client_ids):
    # 根据指纹形状自动选择 metric
    if fp_dim > 6:
        actual_metric = 'trajectory'  # 学习轨迹
    else:
        actual_metric = self.cluster_metric  # 6 维 summary
    
    # 统一使用 agglomerative 确保 metric 生效
    result = REFClustering.cluster(
        self.last_fingerprints, 
        method='agglomerative',
        n_clusters=2, 
        metric=actual_metric
    )
```

---

## 预期效果

### 对于 malicious=3/10 的场景
1. **聚类稳定性提升**: 修复 metric bug 后，聚类结果更稳定
2. **检测率提升**: trajectory 距离更好地区分真假学习
3. **误报率降低**: 内聚度回退 + 历史一致性减少 non-IID 误伤

### 对于 malicious=6/10 的场景
1. **不再被多数绑架**: trusted anchors + 跳过全局统计
2. **渐进剔除**: 连续 N 轮 + 多证据防止误杀
3. **软聚合保护**: learning_score 体系提供平滑的风险梯度

---

## 配置参数

### 新增参数 (PerformanceValidator)
```python
consecutive_threshold: int = 2      # 连续高风险轮数
hard_elimination_risk: float = 0.9  # 硬剔除风险阈值
anchor_stability_rounds: int = 3    # 锚点稳定性要求
```

### 推荐配置
```python
# 针对时序数据 (Sleep-EDF)
cluster_metric='trajectory'
enable_performance_validation=True
perf_weight=0.3

# 针对图像数据 (CIFAR-10)
cluster_metric='wasserstein'
enable_performance_validation=True
perf_weight=0.2
```

---

## 测试建议

1. **回归测试**: 确保 malicious=3 的检测率不下降
2. **多数恶意测试**: 测试 malicious=6 的检测率
3. **稳定性测试**: 多次运行同一配置，观察结果方差
4. **误报率测试**: 在 malicious=0 时测试 FPR

---

## 已知限制

1. trajectory 距离在序列长度 < 3 时退化为欧氏距离
2. 锚点稳定性需要至少 3 轮预热才能生效
3. consecutive_threshold 设置过高可能延迟检测
