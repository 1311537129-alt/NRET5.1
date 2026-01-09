"""
实验运行器 (v5.0 - 软聚合 + 预聚合熔断)

关键改进：
1. 设置 testloader 给 server（用于预聚合检查）
2. 使用 soft_risk_aware 聚合方法
3. 移除事后回滚（改为预聚合熔断）
"""
import numpy as np
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Set

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from config.config import ExperimentConfig, FLConfig, AttackConfig, DefenseConfig
from utils.seed import set_seed
from models.factory import get_model, get_model_class
from data.partition import get_cifar10_dataloaders
from data.sleep_data import get_sleep_edf_dataloaders
from fl.client import FLClient
from fl.server import FLServer


class ExperimentRunner:
    """实验运行器 (v5.0)"""
    
    def __init__(self, seed: int = 42):
        set_seed(seed)
        self.seed = seed
        
        import torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"[RUNNER] Device: {self.device}")
    
    def _get_dataloaders(self, fl_cfg: FLConfig):
        dataset_name = getattr(fl_cfg, 'dataset', 'cifar10')
        
        if dataset_name == 'sleep_edf':
            print(f"[RUNNER] Initializing Sleep-EDF dataset...")
            
            default_path = os.path.join(root_dir, 'data', 'sleep_edf.npz')
            data_path = getattr(fl_cfg, 'data_path', None) or default_path
            
            input_shape = getattr(fl_cfg, 'input_shape', (3, 32, 32))
            output_size = (input_shape[1], input_shape[2])
            n_samples = getattr(fl_cfg, 'n_samples', None)
            
            client_datasets, testloader, _ = get_sleep_edf_dataloaders(
                num_clients=fl_cfg.num_clients,
                data_path=data_path,
                alpha=fl_cfg.alpha,
                batch_size=fl_cfg.batch_size,
                seed=self.seed,
                output_size=output_size,
                num_channels=input_shape[0],
                n_samples=n_samples
            )
            print(f"[RUNNER] Loaded Sleep-EDF, output_size={output_size}")
        else:
            client_datasets, testloader = get_cifar10_dataloaders(
                fl_cfg.num_clients, fl_cfg.alpha, fl_cfg.batch_size, self.seed
            )
            print(f"[RUNNER] Loaded CIFAR-10 dataset")
        
        return client_datasets, testloader
    
    def run_experiment(self, config: ExperimentConfig) -> Dict:
        fl_cfg = config.fl
        atk_cfg = config.attack
        def_cfg = config.defense
        
        if not hasattr(fl_cfg, 'dataset'):
            fl_cfg.dataset = 'cifar10'

        print(f"\n{'='*60}")
        print(f"Experiment: {config.name} (v5.0 Soft Aggregation)")
        print(f"Dataset: {fl_cfg.dataset} | Model: {fl_cfg.model}")
        print(f"Attack: {atk_cfg.attack_type} | Rounds: {fl_cfg.num_rounds}")
        print(f"{'='*60}")
        
        # === 1. 准备数据 ===
        client_datasets, testloader = self._get_dataloaders(fl_cfg)
        
        # === 2. 获取模型类 ===
        model_class = get_model_class(fl_cfg.model)
        
        # === 3. 分配恶意客户端 ===
        mal_ids = set(np.random.choice(fl_cfg.num_clients, fl_cfg.num_malicious, replace=False))
        
        lazy_map = {}
        is_mixed = (atk_cfg.attack_type == 'mixed')
        
        if is_mixed:
            lazy_map = self._assign_mixed_attacks(mal_ids)
        else:
            lazy_type = {
                'real_replay': 'real_replay',
                'partial': 'partial', 
                'plausible': 'plausible',
                'deceptive_synthetic': 'deceptive_synthetic',
                'deceptive_image': 'deceptive_image',
            }.get(atk_cfg.attack_type, None)
            
            if atk_cfg.attack_type != 'backdoor' and lazy_type:
                for c in mal_ids:
                    lazy_map[c] = lazy_type
        
        print(f"Malicious IDs: {mal_ids}")
        print(f"Attack mapping: {lazy_map}")
        
        # === 4. 创建客户端 ===
        input_shape = getattr(fl_cfg, 'input_shape', (3, 32, 32))
        
        # [v5.0+] 恶意多数时也启用 layerwise 检测（方案 B 需要）
        enable_layerwise = (
            fl_cfg.dataset.lower() in ['sleep_edf', 'eeg', 'timeseries']
            or fl_cfg.num_malicious > fl_cfg.num_clients / 2
        )
        
        clients = [
            FLClient(
                client_id=i, 
                dataset=client_datasets[i], 
                model_class=model_class, 
                device=self.device,
                batch_size=fl_cfg.batch_size, 
                dp_epsilon=def_cfg.dp_epsilon, 
                dp_sensitivity=def_cfg.dp_sensitivity,
                trigger_size=atk_cfg.trigger_size, 
                target_label=atk_cfg.target_label,
                num_classes=fl_cfg.num_classes,
                input_shape=input_shape,
                enable_layerwise=enable_layerwise
            )
            for i in range(fl_cfg.num_clients)
        ]
        
        # 初始化攻击
        if atk_cfg.attack_type != 'backdoor' and not is_mixed:
            if lazy_type in ('deceptive_synthetic', 'deceptive_image'):
                print(f"[RUNNER] Pre-initializing {lazy_type} attacks...")
                for cid in mal_ids:
                    clients[cid].set_lazy_attack(
                        lazy_type,
                        forecaster_name=atk_cfg.forecaster_name,
                        chunk_size=atk_cfg.chunk_size,
                        use_mock=atk_cfg.use_mock_forecaster
                    )
            elif lazy_type:
                for cid in mal_ids:
                    clients[cid].set_lazy_attack(lazy_type)
        
        # === 5. 创建服务器 ===
        server = FLServer(
            model_class=model_class, 
            device=self.device,
            enable_lazy_detection=def_cfg.enable_lazy_detection,
            enable_adaptive=getattr(def_cfg, 'enable_adaptive', True),
            enable_temporal=def_cfg.enable_temporal,
            enable_layerwise=enable_layerwise,
            enable_spectral=enable_layerwise,
            min_valid_ratio=getattr(def_cfg, 'min_valid_ratio', 0.5),
            ema_alpha=def_cfg.ema_alpha,
            num_classes=fl_cfg.num_classes,
            input_shape=input_shape,
            strict_mode=True,
            data_type='eeg' if enable_layerwise else 'image',
            cluster_metric='wasserstein',
            accuracy_drop_threshold=0.10,
            risk_decay_factor=5.0,      # [v5.0] 风险衰减系数
            score_decay_rate=0.5,       # [v5.0] 分数衰减率
            # [v5.0+] 性能验证参数
            enable_performance_validation=getattr(def_cfg, 'enable_performance_validation', False),
            perf_weight=getattr(def_cfg, 'perf_weight', 0.2)
        )
        
        # [v5.0] 设置 testloader 用于预聚合检查
        server.set_testloader(testloader)
        
        # === 6. 训练循环 ===
        results = self._training_loop(
            clients, server, testloader, mal_ids, lazy_map,
            fl_cfg, atk_cfg, def_cfg, is_mixed, enable_layerwise
        )
        
        # === 7. 保存结果 ===
        if config.save_results:
            self._save_results(results, config)
        
        return results
    
    def _assign_mixed_attacks(self, mal_ids: Set[int]) -> Dict[int, Optional[str]]:
        mal_list = list(mal_ids)
        n = len(mal_list)
        
        if n >= 4:
            n_bd, n_rr, n_pt = n // 4, n // 4, n // 4
        elif n == 3:
            n_bd, n_rr, n_pt = 1, 1, 1
        elif n == 2:
            n_bd, n_rr, n_pt = 1, 1, 0
        else:
            n_bd, n_rr, n_pt = 1, 0, 0
        
        lazy_map = {}
        idx = 0
        
        for c in mal_list[idx:idx + n_bd]:
            lazy_map[c] = None
        idx += n_bd
        
        for c in mal_list[idx:idx + n_rr]:
            lazy_map[c] = 'real_replay'
        idx += n_rr
        
        for c in mal_list[idx:idx + n_pt]:
            lazy_map[c] = 'partial'
        idx += n_pt
        
        for c in mal_list[idx:]:
            lazy_map[c] = 'plausible'
        
        return lazy_map

    def _training_loop(self, clients, server, testloader, mal_ids, lazy_map,
                       fl_cfg, atk_cfg, def_cfg, is_mixed, enable_layerwise):
        results = {'rounds': [], 'final_accuracy': 0.0}
        attack_types = ['backdoor', 'real_replay', 'partial', 'plausible', 
                        'deceptive_synthetic', 'deceptive_image']
        stats = {f'{k}_detected': 0 for k in attack_types}
        stats.update({f'{k}_total': 0 for k in attack_types})
        stats['honest_flagged'] = stats['honest_total'] = 0
        
        reason_counts = {}
        
        baseline_learned = False
        warmup = def_cfg.warmup_rounds
        
        # [v5.0] 熔断计数
        meltdown_count = 0
        
        for rnd in range(fl_cfg.num_rounds):
            phase = server.threshold_mgr.get_phase(rnd, fl_cfg.num_rounds)
            global_w = server.get_global_weights()
            
            client_results, fingerprints, client_ids = [], [], []
            is_warmup = (rnd < warmup)
            
            # --- 客户端本地训练 ---
            for client in clients:
                is_mal = client.client_id in mal_ids
                
                if is_warmup:
                    cur_mal, cur_lazy = False, None
                else:
                    cur_mal = is_mal
                    cur_lazy = lazy_map.get(client.client_id) if is_mal else None
                
                r = client.local_training(
                    global_w, fl_cfg.local_epochs, fl_cfg.lr, fl_cfg.momentum,
                    cur_mal, cur_lazy, atk_cfg.poison_rate
                )
                r['true_mal'] = is_mal
                r['true_type'] = lazy_map.get(client.client_id, 'backdoor') if is_mal else None
                
                client_results.append(r)
                
                # [v5.1 优先级2 + 优先级4.1] 聚类指纹选择
                # 1. 用 raw_fingerprint（无 DP 噪声），而非 noisy fingerprint
                # 2. 对于时序数据，使用 h_seq (学习轨迹) 替代 6 维 summary
                use_trajectory = enable_layerwise or fl_cfg.dataset.lower() in ['sleep_edf', 'eeg', 'timeseries']
                
                if use_trajectory and 'nret_seq' in r and len(r['nret_seq']) > 0:
                    # [优先级2] 使用学习轨迹 (h_weighted 序列) 进行聚类
                    h_seq = np.array([x['h_weighted'] for x in r['nret_seq']], dtype=np.float32)
                    fingerprints.append(h_seq)
                else:
                    # [优先级4.1] 使用 raw_fingerprint，避免 DP 噪声干扰聚类
                    fingerprints.append(r.get('raw_fingerprint', r['fingerprint']))
                
                client_ids.append(r['client_id'])
            
            # --- 服务器检测与聚合 ---
            skip_defense = (len(mal_ids) == 0)
            
            if is_warmup or skip_defense:
                det = {
                    'client_ids': client_ids,
                    'is_anomaly': np.zeros(len(client_ids), dtype=bool),
                    'scores': np.zeros(len(client_ids)),
                    'reasons': [''] * len(client_ids),
                    'n_anomalies': 0
                }
                server.aggregate(client_results, det, 'fedavg', False)
                det_rate, fpr = 0.0, 0.0
                
                if rnd == warmup - 1 and not skip_defense:
                    honest_results = [r for r in client_results if r['client_id'] not in mal_ids]
                    if honest_results:
                        server.learn_baseline(honest_results)
                        baseline_learned = True
                    server.save_checkpoint()
            else:
                lazy_det = server.detect_lazy(client_results, phase) if baseline_learned else None
                temporal_det = server.detect_temporal(client_results)
                cluster_result = server.cluster_fingerprints(fingerprints, client_ids)
                
                ls_det = server.detect_layerwise_spectral(client_results) if enable_layerwise else None
                
                det = server.detect_anomalies(
                    cluster_result, lazy_det, temporal_det, ls_det, phase
                )
                
                # [v5.0] 使用软聚合
                agg_result = server.aggregate(client_results, det, 'soft_risk_aware', True)
                
                # [v5.0] 检查是否触发熔断
                if not agg_result.get('aggregated', True):
                    if agg_result.get('reason') == 'meltdown_prevention':
                        meltdown_count += 1
                        print(f"  [MELTDOWN #{meltdown_count}] Round {rnd+1} dropped")
                
                if baseline_learned:
                    valid_ids = {cid for i, cid in enumerate(client_ids) if not det['is_anomaly'][i]}
                    valid_results = [r for r in client_results 
                                    if r['client_id'] in valid_ids and r['client_id'] not in mal_ids]
                    if valid_results:
                        server.update_baseline(valid_results, rnd)
                
                # 更新统计
                self._update_stats(stats, client_results, det, mal_ids, lazy_map, is_mixed)
                
                for reason in det.get('reasons', []):
                    if reason:
                        reason_counts[reason] = reason_counts.get(reason, 0) + 1
                
                tp = sum(1 for i, c in enumerate(client_ids) if c in mal_ids and det['is_anomaly'][i])
                fp = sum(1 for i, c in enumerate(client_ids) if c not in mal_ids and det['is_anomaly'][i])
                n_mal = len(mal_ids)
                det_rate = tp / n_mal if n_mal > 0 else 0
                fpr = fp / (fl_cfg.num_clients - n_mal)
            
            # --- 评估 ---
            eval_result = server.evaluate(testloader)
            
            # [v5.0] 保存检查点（如果没触发熔断）
            if not is_warmup:
                server.save_checkpoint()
            
            is_backdoor_attack = (atk_cfg.attack_type == 'backdoor' or is_mixed)
            bd_eval = {'asr': 0.0}
            if is_backdoor_attack:
                bd_eval = server.evaluate_backdoor(testloader, atk_cfg.trigger_size, atk_cfg.target_label)
            
            round_result = {
                'round': rnd + 1,
                'accuracy': eval_result['accuracy'],
                'det_rate': det_rate,
                'fpr': fpr,
                'is_warmup': is_warmup
            }
            if is_backdoor_attack:
                round_result['asr'] = bd_eval['asr']
            
            results['rounds'].append(round_result)
            
            wu_str = '[WU]' if is_warmup else ''
            md_str = f'[MD:{meltdown_count}]' if meltdown_count > 0 and not is_warmup else ''
            if is_backdoor_attack:
                print(f"  R{rnd+1:3d}: {wu_str}{md_str} ACC:{eval_result['accuracy']*100:.1f}% "
                      f"ASR:{bd_eval['asr']*100:.1f}% Det:{det_rate*100:.0f}% FPR:{fpr*100:.0f}%")
            else:
                print(f"  R{rnd+1:3d}: {wu_str}{md_str} ACC:{eval_result['accuracy']*100:.1f}% "
                      f"Det:{det_rate*100:.0f}% FPR:{fpr*100:.0f}%")
        
        results['final_accuracy'] = results['rounds'][-1]['accuracy']
        
        defense_rounds = [r for r in results['rounds'] if not r.get('is_warmup')]
        results['avg_det'] = np.mean([r['det_rate'] for r in defense_rounds]) if defense_rounds else 0
        results['avg_fpr'] = np.mean([r['fpr'] for r in defense_rounds]) if defense_rounds else 0
        results['stats'] = stats
        results['reason_counts'] = reason_counts
        results['meltdown_count'] = meltdown_count
        
        self._print_summary(stats, reason_counts, meltdown_count)
        
        return results

    def _update_stats(self, stats: Dict, client_results: List[Dict], det: Dict,
                      mal_ids: Set[int], lazy_map: Dict, is_mixed: bool):
        for i, cid in enumerate(det['client_ids']):
            flagged = det['is_anomaly'][i]
            is_mal = client_results[i].get('true_mal', False)
            true_type = client_results[i].get('true_type')
            
            if is_mal and flagged:
                key = true_type if true_type else 'backdoor'
                detected_key = f'{key}_detected'
                if detected_key in stats:
                    stats[detected_key] += 1
            elif not is_mal and flagged:
                stats['honest_flagged'] += 1
        
        n_mal = len(mal_ids)
        n_clients = len(client_results)
        
        if is_mixed:
            for c, t in lazy_map.items():
                key = 'backdoor' if t is None else t
                total_key = f'{key}_total'
                if total_key in stats:
                    stats[total_key] += 1
        else:
            if mal_ids:
                first_mal = list(mal_ids)[0]
                atk_type = lazy_map.get(first_mal)
                key = 'backdoor' if atk_type is None else atk_type
                total_key = f'{key}_total'
                if total_key in stats:
                    stats[total_key] += n_mal
        
        stats['honest_total'] += (n_clients - n_mal)

    def _print_summary(self, stats: Dict, reason_counts: Dict, meltdown_count: int = 0):
        print(f"\n=== Summary ===")
        for k in ['backdoor', 'real_replay', 'partial', 'plausible', 'deceptive_synthetic', 'deceptive_image']:
            total = stats.get(f'{k}_total', 0)
            if total > 0:
                detected = stats.get(f'{k}_detected', 0)
                rate = detected / total * 100
                print(f"  {k}: {detected}/{total} ({rate:.0f}%)")
        
        if stats['honest_total'] > 0:
            fp_rate = stats['honest_flagged'] / stats['honest_total'] * 100
            print(f"  FP: {stats['honest_flagged']}/{stats['honest_total']} ({fp_rate:.0f}%)")
        
        if meltdown_count > 0:
            print(f"  Meltdowns prevented: {meltdown_count}")
        
        if reason_counts:
            print(f"\n=== Detection Reasons ===")
            for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
                print(f"  {reason}: {count}")

    def _save_results(self, results: Dict, config: ExperimentConfig):
        os.makedirs(config.results_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        dataset_name = getattr(config.fl, 'dataset', 'cifar10')
        filename = f"{config.results_dir}/{config.name}_{dataset_name}_{timestamp}.json"
        
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert(i) for i in obj]
            return obj
        
        with open(filename, 'w') as f:
            json.dump(convert(results), f, indent=2)
        print(f"\nResults saved: {filename}")
