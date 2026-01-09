# FL Defense Framework

联邦学习防御框架 - 从v4.2和v4.3单体代码模块化重构

## 目录结构

```
fl_defense_framework/
├── config/                 # 配置管理
│   └── config.py          # FLConfig, AttackConfig, DefenseConfig, ExperimentConfig
│
├── models/                 # 神经网络模型
│   ├── base.py            # 模型工具函数 (GroupNorm替换, 模型参数获取)
│   ├── resnet.py          # ResNet18_CIFAR (GroupNorm版本)
│   └── simple_cnn.py      # 简单CNN模型
│
├── data/                   # 数据分区
│   └── partition.py       # Non-IID数据分区 (Dirichlet分布)
│
├── attacks/                # 攻击实现
│   ├── backdoor.py        # BackdoorAttack (后门攻击, 触发器注入)
│   └── lazy_attacks.py    # ReplayAttack, PartialTrainingAttack, PlausibleAttack
│
├── defense/                # 防御机制 ⭐核心模块
│   ├── nret.py            # NRET指纹生成 (TE能量, 熵值, 哈希链)
│   ├── clustering.py      # REF聚类 (KMeans/Agglomerative, Wasserstein距离)
│   ├── threshold.py       # 自适应阈值管理器 (EMA基线更新)
│   ├── lazy_detection.py  # 偷懒检测 (噪声/重放/部分训练检测)
│   ├── temporal.py        # 时序检测 (v4.3: 余弦相似度重放检测)
│   └── anomaly.py         # 综合异常检测器 (整合所有检测机制)
│
├── fl/                     # 联邦学习核心
│   ├── client.py          # FLClient (本地训练, NRET生成, 攻击支持)
│   ├── server.py          # FLServer (聚合, 检测编排, 评估)
│   └── aggregation.py     # 聚合算法 (FedAvg, Median, TrimmedMean, Krum, RiskAware)
│
├── utils/                  # 工具函数
│   ├── seed.py            # 随机种子设置
│   └── dp.py              # 差分隐私 (Laplace/Gaussian噪声)
│
├── experiments/            # 实验管理
│   └── runner.py          # ExperimentRunner (完整训练循环, 统计, 结果保存)
│
├── integration.py          # 外部攻击集成接口 ⭐
└── run.py                  # CLI入口
```

## 核心功能

### 1. 防御机制 (来自v4.2和v4.3)

**v4.2 高投毒率防御特性:**
- 最大簇优先策略: 非最大簇客户端+0.5异常分数
- 全局中值距离检测: 距离过远的簇+0.2异常分数
- 风险感知聚合: `w = exp(-score * 6.0)`, 高分客户端权重趋近0.01

**v4.3 时序检测特性:**
- 余弦相似度检测: `cos(Δw^t, Δw^(t-1)) > 0.95` → 重放嫌疑
- 历史追踪: 维护每个客户端最近3轮更新
- 累积评分: EMA方式累积时序异常

### 2. 攻击类型

| 攻击类型 | 描述 | 检测方法 |
|---------|------|---------|
| Backdoor | 后门触发器注入 | 聚类+NRET指纹 |
| Real Replay | 重放之前的更新 | 时序相似度 |
| Partial Training | 仅1 epoch/5 batches | 噪声水平检测 |
| Plausible Gaussian | N(μ,σ)伪造更新 | 熵值偏差检测 |
| **Deceptive Synthetic** ⭐ | TimesFM/Chronos生成fake data训练 | **难以检测** |

### 3. Deceptive Synthetic Attack (新增)

这是论文 "Deceptive Synthetic Updates: Stealth Free-Rider Attack on Model Aggregation in FL" 中的攻击。

**攻击原理:**
1. 使用 TimesFM/Chronos 等预训练时序模型生成 fake dataset
2. 用 fake dataset 进行正常本地训练
3. 产生的更新在统计特征上与诚实客户端几乎相同

**为什么难以检测:**
- 更新范数、方向、熵增都与正常训练一致
- NRET 指纹无法区分
- 需要验证数据集质量或模型在真实数据上的性能

**使用方法:**
```python
from fl_defense_framework.attacks import (
    DeceptiveSyntheticAttack,
    ImageDeceptiveSyntheticAttack,
    create_forecaster
)

# 方式1: 直接使用攻击类
attack = ImageDeceptiveSyntheticAttack(
    forecaster_name='timesfm_200m',  # 或 'chronos_bolt_small'
    chunk_size=64,
    use_mock=True  # 测试时用mock，生产时用False
)
attack.set_real_dataloader(train_loader)
updates = attack.generate_update(model, global_weights, train_loader, epochs=5)

# 方式2: 通过客户端设置
client.set_lazy_attack('deceptive_image', forecaster_name='timesfm_200m')

# 方式3: 使用预设配置
from fl_defense_framework.config import PRESET_CONFIGS
config = PRESET_CONFIGS['deceptive_timesfm']
```

**支持的Forecaster模型:**
- `timesfm_200m` - TimesFM 200M参数版本
- `timesfm_500m` - TimesFM 500M参数版本
- `chronos_bolt_small` - Amazon Chronos Bolt Small
- `chronos_bolt_base` - Amazon Chronos Bolt Base

## 快速开始

### 基础用法

```python
from fl_defense_framework.experiments import ExperimentRunner
from fl_defense_framework.config import ExperimentConfig, AttackConfig

# 创建实验运行器
runner = ExperimentRunner(seed=42)

# 配置实验
config = ExperimentConfig(
    name='backdoor_test',
    attack=AttackConfig(attack_type='backdoor', num_malicious=4)
)

# 运行实验
results = runner.run_experiment(config)
```

### 运行所有攻击测试

```python
runner = ExperimentRunner(seed=42)
all_results = runner.run_all_attacks()
```

### CLI使用

```bash
# 单个攻击类型
python run.py --attack backdoor --clients 10 --malicious 4 --rounds 60

# Deceptive Synthetic 攻击
python run.py --attack deceptive_image --forecaster timesfm_200m --clients 10 --malicious 3

# 使用真实forecaster (需要安装)
python run.py --attack deceptive_image --use-real-forecaster --forecaster chronos_bolt_small

# 所有攻击类型
python run.py --all

# 混合攻击
python run.py --attack mixed --clients 10 --malicious 4
```

## 与外部攻击代码集成

使用 `integration.py` 提供的 `DefenseWrapper` 类:

```python
from fl_defense_framework.integration import DefenseWrapper

# 创建防御包装器
defense = DefenseWrapper(num_clients=100)

# 在训练循环中使用
for round_idx in range(num_rounds):
    # 从你的攻击代码获取客户端更新
    client_updates = {
        0: update_vector_0,  # np.ndarray
        1: update_vector_1,
        ...
    }
    
    # 使用防御系统处理
    result = defense.process_round(client_updates)
    
    # 获取聚合结果
    aggregated_update = result['aggregated_update']
    excluded_clients = result['excluded_clients']
    
    # 应用到全局模型
    apply_update_to_global_model(aggregated_update)
```

### 与 free_rider_attack 集成示例

```python
import sys
sys.path.append('/path/to/fl_defense_framework')
sys.path.append('/path/to/free_rider_attack')

from fl_defense_framework.integration import DefenseWrapper
from free_rider_attack.attacks.free_rider import FreeRiderAttack

# 初始化
defense = DefenseWrapper(num_clients=10)
attack = FreeRiderAttack(...)

# 训练循环
for round_idx in range(num_rounds):
    # 获取客户端更新 (包含攻击者的伪造更新)
    updates = get_all_client_updates(attack, round_idx)
    
    # 防御系统处理
    result = defense.process_round(updates)
    
    print(f"Round {round_idx}: 排除 {len(result['excluded_clients'])} 个客户端")
```

## 配置选项

### DefenseConfig

```python
@dataclass
class DefenseConfig:
    warmup_rounds: int = 5           # 预热轮数
    dp_epsilon: float = 1.0          # DP隐私预算
    dp_sensitivity: float = 0.1      # DP敏感度
    ema_alpha: float = 0.3           # EMA更新系数
    enable_temporal: bool = True     # 启用时序检测
    enable_lazy_detection: bool = True  # 启用偷懒检测
    aggregation_method: str = 'risk_aware'  # 聚合方法
    temporal_similarity_threshold: float = 0.95  # 时序相似度阈值
    temporal_history_length: int = 3  # 时序历史长度
```

### 预设配置

```python
from fl_defense_framework.config import PRESET_CONFIGS

# 可用预设
configs = [
    'backdoor_basic',      # 基础后门攻击
    'high_poison_40',      # 40%高投毒率
    'lazy_replay',         # 重放攻击
    'lazy_partial',        # 部分训练攻击
    'lazy_plausible',      # 高斯伪造攻击
    'deceptive_timesfm',   # Deceptive Synthetic (TimesFM mock)
    'deceptive_chronos',   # Deceptive Synthetic (Chronos mock)
    'deceptive_real_timesfm',  # Deceptive Synthetic (真实TimesFM)
    'mixed_attack',        # 混合攻击
]

config = PRESET_CONFIGS['deceptive_timesfm']
```

## 依赖

**基础依赖:**
```
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.19.0
scipy>=1.7.0
scikit-learn>=0.24.0
```

**Deceptive Synthetic 攻击额外依赖 (可选):**
```bash
# TimesFM (Google)
pip install timesfm

# Chronos (Amazon)
pip install chronos-forecasting
```

> 注意: 不安装真实forecaster时，框架会使用Mock实现进行测试。

## 文件来源

- v4.2: `nret_federated_v4_2_high_poison_defense.py` - 高投毒率防御
- v4.3: `nret_federated_v4_3_temporal_defense.py` - 时序检测增强

## License

MIT
