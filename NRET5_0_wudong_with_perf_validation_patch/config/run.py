#!/usr/bin/env python3
"""
NRET联邦学习防御框架 - 主入口
================================
用法:
    # 运行 CIFAR-10 + ResNet18 (默认)
    python run.py --attack backdoor
    
    # 运行 Sleep-EDF + ConvNeXt V2
    python run.py --dataset sleep_edf --model_name convnextv2 --data_path /path/to/sleep_edf.npz
    
    # 运行所有攻击测试
    python run.py --all
    
    # 自定义配置
    python run.py --attack mixed --clients 10 --malicious 4 --rounds 60
"""
import argparse
import sys
import os

# 添加父目录到路径（支持直接运行）
if __name__ == '__main__' and not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 根据运行方式选择导入方式
if __package__:
    from .config.config import ExperimentConfig, FLConfig, AttackConfig, DefenseConfig, DATASET_PRESETS
    from .experiments.runner import ExperimentRunner
else:
    from config.config import ExperimentConfig, FLConfig, AttackConfig, DefenseConfig, DATASET_PRESETS
    from experiments.runner import ExperimentRunner


def parse_args():
    parser = argparse.ArgumentParser(description='NRET FL Defense Framework')
    
    # ========== 数据集与模型配置 ==========
    parser.add_argument('--dataset', type=str, default='cifar10',
                       choices=['cifar10', 'sleep_edf'],
                       help='Dataset to use (default: cifar10)')
    parser.add_argument('--model_name', type=str, default='resnet18',
                       choices=['resnet18', 'simplecnn', 'convnextv2'],
                       help='Model architecture (default: resnet18)')
    parser.add_argument('--data_path', type=str, default='',
                       help='Path to dataset file (required for sleep_edf)')
    
    # ========== 攻击配置 ==========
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
                       help='Use real forecaster instead of mock (requires pip install)')
    
    # ========== FL配置 ==========
    parser.add_argument('--clients', type=int, default=10, help='Number of clients')
    parser.add_argument('--malicious', type=int, default=3, help='Number of malicious clients')
    parser.add_argument('--rounds', type=int, default=60, help='Number of FL rounds')
    parser.add_argument('--epochs', type=int, default=5, help='Local epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--alpha', type=float, default=1.0, help='Dirichlet alpha')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    
    # ========== 防御配置 ==========
    parser.add_argument('--warmup', type=int, default=15, help='Warmup rounds')
    parser.add_argument('--no-temporal', action='store_true', help='Disable temporal detection')
    parser.add_argument('--aggregation', type=str, default='risk_aware',
                       choices=['fedavg', 'median', 'krum', 'risk_aware'],
                       help='Aggregation method')
    
    # ========== 其他 ==========
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--no-save', action='store_true', help='Do not save results')
    
    return parser.parse_args()


def get_dataset_config(args):
    """
    根据数据集名称自动设置相关参数
    
    Returns:
        num_classes, input_shape
    """
    if args.dataset == 'sleep_edf':
        num_classes = 5
        input_shape = (3, 128, 128)  # STFT 谱图转 RGB
        print(f"[CONFIG] Sleep-EDF detected: num_classes={num_classes}, input_shape={input_shape}")
        
        # 检查数据路径
        if not args.data_path:
            print("[WARNING] --data_path not specified for sleep_edf dataset")
    else:
        # CIFAR-10 默认配置
        num_classes = 10
        input_shape = (3, 32, 32)
        print(f"[CONFIG] CIFAR-10: num_classes={num_classes}, input_shape={input_shape}")
    
    return num_classes, input_shape


def main():
    args = parse_args()
    
    # 获取数据集相关配置
    num_classes, input_shape = get_dataset_config(args)
    
    # 模型兼容性检查
    if args.dataset == 'sleep_edf' and args.model_name == 'simplecnn':
        print("[WARNING] SimpleCNN may not work well with 128x128 input. Consider using convnextv2.")
    
    if args.model_name == 'convnextv2' and args.dataset == 'cifar10':
        print("[INFO] Using ConvNeXt V2 with CIFAR-10. Input will be resized to model requirements.")
    
    print(f"[CONFIG] Dataset: {args.dataset}, Model: {args.model_name}")
    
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
                'batch_size': args.batch_size,
                'alpha': args.alpha,
                'model': args.model_name,
                'num_classes': num_classes,
                'dataset': args.dataset,
                'data_path': args.data_path,
                'input_shape': input_shape,
                'lr': args.lr,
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
            name=f'{args.dataset}_{args.model_name}_{args.attack}_experiment',
            fl=FLConfig(
                num_clients=args.clients,
                num_malicious=args.malicious,
                num_rounds=args.rounds,
                local_epochs=args.epochs,
                batch_size=args.batch_size,
                alpha=args.alpha,
                model=args.model_name,
                num_classes=num_classes,
                dataset=args.dataset,
                data_path=args.data_path,
                input_shape=input_shape,
                lr=args.lr,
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
        runner.run_experiment(config)


if __name__ == '__main__':
    main()
