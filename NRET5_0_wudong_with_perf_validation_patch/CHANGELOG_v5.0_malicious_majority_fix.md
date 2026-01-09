# v5.0+ 恶意多数场景修复说明

## 问题描述
当 `malicious=6`（超过 50%）时：
- 每轮 dry-run 预测 ACC 会从 88% 掉到 68.2%
- 触发熔断 (MELTDOWN)，整轮聚合被丢弃
- 模型参数几乎不更新，ACC 长期卡在 88%

**根本原因**：>50% 时恶意客户端成为多数，基于 median 的中心计算被"恶意多数定义为正常"

## 本次修复内容

### 1. 熔断恢复机制 (核心修复)
**文件**: `fl/server.py`

添加 `_recover_from_meltdown()` 方法：
- 熔断触发时不再直接丢弃轮次
- 逐步减少客户端数量（60% → 50% → 40% → 30% → 20%）
- 只保留风险最低的子集进行聚合
- 直到 dry-run 不再崩溃

```python
def _recover_from_meltdown(self, updates, cids, risk_scores, method):
    order = np.argsort(risk_scores)  # 低风险在前
    for keep_ratio in [0.6, 0.5, 0.4, 0.3, 0.2]:
        k = max(2, int(len(updates) * keep_ratio))
        idx = order[:k]
        sub_updates = [updates[i] for i in idx]
        sub_cids = [cids[i] for i in idx]
        sub_risk = risk_scores[idx]
        if not self._check_meltdown(sub_updates, sub_risk, method):
            return sub_updates, sub_cids, sub_risk
    return None
```

### 2. 方案 B - Trusted Anchors 中心计算
**文件**: `fl/server.py`

修改 `LayerwiseSpectralDetector.detect()` 和 `_detect_fingerprint_anomalies()`：
- 使用 `PerformanceValidator.get_trusted_anchors()` 选择可信锚点
- 用可信客户端的指纹计算中心，而非全体 median
- 即使恶意占 60%，只要有诚实客户端在验证集上表现好，中心就不会被恶意多数绑架

```python
# detect_layerwise_spectral 中获取 trusted anchors
trusted_ids = self.performance_validator.get_trusted_anchors(
    self.model, results, top_k=max(2, int(len(results) * 0.3))
)

# 检测器使用 trusted anchors 计算中心
if trusted_client_ids and len(trusted_client_ids) >= 2:
    tset = set(trusted_client_ids)
    mask = np.array([cid in tset for cid in client_ids])
    if mask.sum() >= 2:
        cluster_center = np.median(full_fps[mask], axis=0)
```

### 3. [重要] CIFAR10 恶意多数时启用 LayerwiseDetector
**文件**: `experiments/runner.py`

原来的逻辑只对 `sleep_edf/eeg/timeseries` 启用 layerwise 检测，CIFAR10 默认关闭。
这导致方案 B 的 trusted anchors 逻辑**根本不会执行**。

**修复**：
```python
# 原来
enable_layerwise = fl_cfg.dataset.lower() in ['sleep_edf', 'eeg', 'timeseries']

# 修复后
enable_layerwise = (
    fl_cfg.dataset.lower() in ['sleep_edf', 'eeg', 'timeseries']
    or fl_cfg.num_malicious > fl_cfg.num_clients / 2
)
```

### 4. [重要] 熔断判断口径一致性
**文件**: `fl/server.py`

原来 `_check_meltdown()` 中：
- `prev_acc` 用的是 `accuracy_history[-1]`（全量 test 的 acc）
- `temp_acc` 用的是 `_evaluate_model()`（500 samples 快评）

这导致 drop 被夸大，出现"每轮都说要掉 19.8%"的误判。

**修复**：
```python
# 原来
prev_acc = self.accuracy_history[-1]
temp_acc = self._evaluate_model(temp_model)

# 修复后（同口径对比）
prev_acc = self._evaluate_model(self.model)  # 用同样的 500 samples 快评
temp_acc = self._evaluate_model(temp_model)
```

## 使用方式

确保启用性能验证：
```python
server = FLServer(
    model_class=YourModel,
    enable_performance_validation=True,  # 必须开启
    perf_weight=0.5,
    # 其他参数...
)
```

## 预期效果

| 场景 | 修复前 | 修复后 |
|------|--------|--------|
| malicious=3 (30%) | ✅ 正常 | ✅ 正常 |
| malicious=6 (60%) | ❌ 持续熔断，ACC卡住 | ✅ 熔断恢复 + trusted anchors |

## 关键日志变化

修复前：
```
[MELTDOWN] Dry-run detected crash. Dropping this round.
[MELTDOWN #2] Round 12 dropped
...（重复，每轮都说掉 19.8%）
```

修复后：
```
[DRY-RUN] Would drop 8.2% (from 85.4% to 77.2%)  # 口径一致后 drop 更准确
[MELTDOWN-RECOVER] Retrying with 4 lowest-risk clients
[SERVER] Applying update: norm=xxx
```

## 注意事项

1. 熔断恢复机制会减少参与聚合的客户端数量，训练速度可能略慢
2. 性能验证需要额外的模型评估开销
3. 如果所有客户端都是恶意的（极端情况），仍会触发不可恢复熔断
4. CIFAR10 + malicious > 50% 时会自动启用 layerwise 检测
