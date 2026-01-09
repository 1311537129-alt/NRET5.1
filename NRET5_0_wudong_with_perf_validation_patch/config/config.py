"""
配置管理模块
"""
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class DatasetConfig:
    """数据集配置"""
    name: str = "cifar10"  # 'cifar10', 'sleep_edf'
    data_path: str = ""    # Sleep-EDF 数据路径
    input_shape: tuple = (3, 32, 32)  # (C, H, W)
    num_classes: int = 10
    
    def __post_init__(self):
        """根据数据集名称自动设置参数"""
        if self.name == "sleep_edf":
            self.num_classes = 5
            self.input_shape = (3, 128, 128)  # STFT 谱图 RGB
        elif self.name == "cifar10":
            self.num_classes = 10
            self.input_shape = (3, 32, 32)


# 数据集预设配置
DATASET_PRESETS = {
    'cifar10': {
        'num_classes': 10,
        'input_shape': (3, 32, 32),
    },
    'sleep_edf': {
        'num_classes': 5,
        'input_shape': (3, 128, 128),
    },
}


@dataclass
class FLConfig:
    """联邦学习基础配置"""
    num_clients: int = 10
    num_malicious: int = 3
    num_rounds: int = 60
    local_epochs: int = 5
    batch_size: int = 64
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1e-4
    alpha: float = 1.0  # Dirichlet参数
    model: str = "resnet18"  # 'resnet18', 'simplecnn', 'convnextv2'
    num_classes: int = 10
    device: str = "cuda"
    seed: int = 42
    # 数据集配置
    dataset: str = "cifar10"  # 'cifar10', 'sleep_edf'
    data_path: str = ""  # Sleep-EDF 数据路径
    input_shape: tuple = (3, 32, 32)


@dataclass
class AttackConfig:
    """攻击配置"""
    attack_type: str = "backdoor"  # 'backdoor', 'real_replay', 'partial', 'plausible', 'deceptive_synthetic', 'deceptive_image', 'mixed'
    trigger_size: int = 3
    target_label: int = 0
    poison_rate: float = 0.3
    partial_epochs: int = 1
    partial_batches: int = 5
    noise_scale: float = 0.1
    # Deceptive Synthetic 攻击特定参数
    forecaster_name: str = "timesfm_200m"  # 'timesfm_200m', 'timesfm_500m', 'chronos_bolt_small', 'chronos_bolt_base'
    chunk_size: int = 64
    use_mock_forecaster: bool = True  # 测试时使用mock，生产时设为False
    num_malicious: int = 3  # 恶意客户端数量


@dataclass
class DefenseConfig:
    """防御配置"""
    enable_lazy_detection: bool = True
    enable_adaptive: bool = True
    enable_temporal: bool = True
    warmup_rounds: int = 15
    aggregation_method: str = "risk_aware"
    min_valid_ratio: float = 0.3
    ema_alpha: float = 0.3
    dp_epsilon: float = 5.0
    dp_sensitivity: float = 0.1
    temporal_similarity_threshold: float = 0.95
    temporal_history_length: int = 3
    # v5.1 FLTrust 参数
    enable_fltrust: bool = True           # 启用 FLTrust 锚点防御
    trust_power: float = 2.0              # trust 分数的幂次（越大惩罚越强）
    root_batches: int = 2                 # root gradient 计算使用的 batch 数
    # [v5.0+] 性能验证参数
    enable_performance_validation: bool = False   # 启用性能验证
    perf_weight: float = 0.2                     # 性能风险权重（先小一点）


@dataclass
class ExperimentConfig:
    """实验配置"""
    name: str = "experiment"
    fl: FLConfig = field(default_factory=FLConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    defense: DefenseConfig = field(default_factory=DefenseConfig)
    save_results: bool = True
    results_dir: str = "./results"


PRESET_CONFIGS = {
    'backdoor_basic': ExperimentConfig(name='backdoor_basic'),
    'high_poison_40': ExperimentConfig(
        name='high_poison_40',
        fl=FLConfig(num_malicious=4),
        attack=AttackConfig(poison_rate=0.4),
    ),
    'lazy_replay': ExperimentConfig(name='lazy_replay', attack=AttackConfig(attack_type='real_replay')),
    'lazy_partial': ExperimentConfig(name='lazy_partial', attack=AttackConfig(attack_type='partial')),
    'lazy_plausible': ExperimentConfig(name='lazy_plausible', attack=AttackConfig(attack_type='plausible')),
    # Deceptive Synthetic 攻击配置
    'deceptive_timesfm': ExperimentConfig(
        name='deceptive_timesfm',
        fl=FLConfig(num_malicious=3),
        attack=AttackConfig(
            attack_type='deceptive_image',
            forecaster_name='timesfm_200m',
            use_mock_forecaster=True
        ),
    ),
    'deceptive_chronos': ExperimentConfig(
        name='deceptive_chronos',
        fl=FLConfig(num_malicious=3),
        attack=AttackConfig(
            attack_type='deceptive_image',
            forecaster_name='chronos_bolt_small',
            use_mock_forecaster=True
        ),
    ),
    'deceptive_real_timesfm': ExperimentConfig(
        name='deceptive_real_timesfm',
        fl=FLConfig(num_malicious=3),
        attack=AttackConfig(
            attack_type='deceptive_image',
            forecaster_name='timesfm_200m',
            use_mock_forecaster=False  # 使用真实模型
        ),
    ),
    'mixed_attack': ExperimentConfig(
        name='mixed_attack',
        fl=FLConfig(num_malicious=4),
        attack=AttackConfig(attack_type='mixed'),
    ),
}
