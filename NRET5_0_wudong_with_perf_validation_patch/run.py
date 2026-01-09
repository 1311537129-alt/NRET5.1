#!/usr/bin/env python3
"""
NRET联邦学习防御框架 - 主入口 (v4.6)
=====================================
用法:
    # Sleep-EDF + Deceptive 攻击 (快速测试)
    python run.py --dataset sleep_edf --attack deceptive_image --rounds 10 --warmup 3 --epochs 3 --data-size 0.1

    # CIFAR-10 + Deceptive 攻击
    python run.py --dataset cifar10 --attack deceptive_image --rounds 30 --warmup 15 --epochs 5
"""
import argparse
import sys
import os

# 核心修复: 强制将当前目录加入系统路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from config.config import ExperimentConfig, FLConfig, AttackConfig, DefenseConfig
    from experiments.runner import ExperimentRunner
except ImportError as e:
    print("❌ 导入错误: 请确保你在 'fl_defense_framework' 目录下运行 python run.py")
    print(f"错误详情: {e}")
    sys.exit(1)


def get_dataset_config(dataset_name: str):
    """根据数据集名称返回对应的配置"""
    dataset_configs = {
        'cifar10': ((3, 32, 32), 10),
        'sleep_edf': ((3, 32, 32), 5),
    }
    
    if dataset_name not in dataset_configs:
        print(f"⚠️ 未知数据集 '{dataset_name}'，使用默认配置 (CIFAR-10)")
        return dataset_configs['cifar10']
    
    return dataset_configs[dataset_name]


def main():
    parser = argparse.ArgumentParser(description='NRET FL Defense Framework v4.6')
    
    # -----------------------------------------------------------
    # 数据集与模型配置
    # -----------------------------------------------------------
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'sleep_edf'],
                        help='Dataset to use')
    parser.add_argument('--model_name', type=str, default='resnet18',
                        choices=['resnet18', 'simplecnn', 'convnextv2'],
                        help='Model architecture name')

    # 攻击配置
    parser.add_argument('--attack', type=str, default='backdoor',
                        choices=['backdoor', 'real_replay', 'partial', 'plausible', 
                                 'deceptive_synthetic', 'deceptive_image', 'mixed'],
                        help='Attack type')
    parser.add_argument('--all', action='store_true', help='Run all attack types')
    
    # Deceptive攻击专用参数
    parser.add_argument('--forecaster', type=str, default='timesfm_200m',
                        choices=['timesfm_200m', 'timesfm_500m', 
                                 'chronos_bolt_small', 'chronos_bolt_base'],
                        help='Forecaster model for deceptive attacks')
    parser.add_argument('--chunk-size', type=int, default=64,
                        help='Chunk size for deceptive synthetic generation')
    parser.add_argument('--use-real-forecaster', action='store_true',
                        help='Use real forecaster instead of mock')
    
    # FL配置
    parser.add_argument('--clients', type=int, default=10, help='Number of clients')
    parser.add_argument('--malicious', type=int, default=3, help='Number of malicious clients')
    parser.add_argument('--rounds', type=int, default=60, help='Total FL rounds')
    parser.add_argument('--epochs', type=int, default=5, help='Local epochs per round')
    parser.add_argument('--alpha', type=float, default=1.0, help='Dirichlet alpha for Non-IID')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    
    # [新增] 数据量控制
    parser.add_argument('--data-size', type=float, default=1.0,
                        help='Data size ratio (0.1 = 10%%, 1.0 = 100%%)')
    parser.add_argument('--n-samples', type=int, default=None,
                        help='Number of samples for Sleep-EDF (overrides --data-size)')
    
    # 防御配置
    parser.add_argument('--warmup', type=int, default=15, help='Warmup rounds')
    parser.add_argument('--no-temporal', action='store_true', help='Disable temporal detection')
    parser.add_argument('--aggregation', type=str, default='risk_aware',
                        choices=['fedavg', 'median', 'krum', 'risk_aware'],
                        help='Aggregation method')
    
    # 其他
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--no-save', action='store_true', help='Do not save results')
    
    args = parser.parse_args()
    
    # 获取数据集配置
    input_shape, num_classes = get_dataset_config(args.dataset)
    
    # [新增] 计算实际样本数
    if args.n_samples is not None:
        n_samples = args.n_samples
    elif args.data_size < 1.0:
        # 默认 Sleep-EDF 全量约 33w 样本，CIFAR-10 约 5w
        base_samples = 330000 if args.dataset == 'sleep_edf' else 50000
        n_samples = int(base_samples * args.data_size)
    else:
        n_samples = None  # 使用全量数据
    
    print(f"\n{'='*60}")
    print(f"🔵 NRET Defense Framework v4.6")
    print(f"{'='*60}")
    print(f"📊 数据集: {args.dataset}")
    print(f"🔢 数据量: {args.data_size*100:.0f}%" + (f" ({n_samples} samples)" if n_samples else " (全量)"))
    print(f"🧠 模型: {args.model_name}")
    print(f"⚔️  攻击: {args.attack}")
    print(f"🔄 总轮数: {args.rounds}, Warmup: {args.warmup}, Local Epochs: {args.epochs}")
    print(f"👥 客户端: {args.clients} (恶意: {args.malicious})")
    print(f"{'='*60}\n")
    
    # 创建运行器
    runner = ExperimentRunner(seed=args.seed)
    
    if args.all:
        # 运行所有攻击
        base_config = {
            'fl': {
                'num_clients': args.clients,
                'num_malicious': args.malicious,
                'num_rounds': args.rounds,
                'local_epochs': args.epochs,
                'alpha': args.alpha,
                'model': args.model_name,
                'dataset': args.dataset,
                'input_shape': input_shape,
                'num_classes': num_classes,
                'lr': args.lr,
                'n_samples': n_samples,  # [新增]
            },
            'defense': {
                'warmup_rounds': args.warmup,
                'enable_temporal': not args.no_temporal,
                'aggregation_method': args.aggregation,
            }
        }
        runner.run_all_attacks(base_config)
    else:
        # 运行单个攻击
        config = ExperimentConfig(
            name=f'{args.attack}_{args.dataset}',
            fl=FLConfig(
                num_clients=args.clients,
                num_malicious=args.malicious,
                num_rounds=args.rounds,
                local_epochs=args.epochs,
                alpha=args.alpha,
                model=args.model_name,
                lr=args.lr,
                batch_size=args.batch_size,
            ),
            attack=AttackConfig(
                attack_type=args.attack,
                forecaster_name=args.forecaster,
                chunk_size=args.chunk_size,
                use_mock_forecaster=not args.use_real_forecaster,
            ),
            defense=DefenseConfig(
                warmup_rounds=args.warmup,
                enable_temporal=not args.no_temporal,
                aggregation_method=args.aggregation,
            ),
            save_results=not args.no_save,
        )
        
        # 强制覆盖配置
        config.fl.dataset = args.dataset
        config.fl.input_shape = input_shape
        config.fl.num_classes = num_classes
        
        # [新增] 设置数据量
        if n_samples is not None:
            config.fl.n_samples = n_samples
        
        print(f"✅ 配置已应用: dataset={config.fl.dataset}, "
              f"input_shape={config.fl.input_shape}, "
              f"num_classes={config.fl.num_classes}")
        if n_samples:
            print(f"✅ 数据量限制: {n_samples} samples")
            
        runner.run_experiment(config)


if __name__ == '__main__':
    main()
