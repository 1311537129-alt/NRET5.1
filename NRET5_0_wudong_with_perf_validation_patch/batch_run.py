#!/usr/bin/env python3
"""
NRET 批量实验运行脚本 (Python版)
=====================================
功能:
  - 自动连续运行多个实验
  - 记录每个实验的运行时间
  - 失败时可选择继续或停止
  - 支持断点续跑
  - 生成汇总报告

使用方法:
    python batch_run.py                    # 运行所有实验
    python batch_run.py --start 2          # 从第2个实验开始
    python batch_run.py --only 1 3         # 只运行第1和第3个实验
    python batch_run.py --dry-run          # 只打印命令，不执行
    
后台运行:
    nohup python batch_run.py > batch.log 2>&1 &
"""

import subprocess
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path

# ============================================
# 在这里定义你的实验列表
# ============================================
EXPERIMENTS = [
    {
        "name": "SleepEDF_mal3",
        "description": "SleepEDF + Deceptive Image + 3 malicious",
        "args": [
            "--dataset", "sleep_edf",
            "--attack", "deceptive_image",
            "--clients", "10",
            "--malicious", "3",
            "--rounds", "30",
            "--warmup", "15",
            "--epochs", "5",
            "--data-size", "0.3",
        ]
    },
    {
        "name": "CIFAR10_mal3",
        "description": "CIFAR-10 + Deceptive Image + 3 malicious",
        "args": [
            "--dataset", "cifar10",
            "--attack", "deceptive_image",
            "--clients", "10",
            "--malicious", "3",
            "--rounds", "30",
            "--warmup", "15",
            "--epochs", "5",
            "--data-size", "1.0",
        ]
    },
    {
        "name": "CIFAR10_mal6",
        "description": "CIFAR-10 + Deceptive Image + 6 malicious",
        "args": [
            "--dataset", "cifar10",
            "--attack", "deceptive_image",
            "--clients", "10",
            "--malicious", "6",
            "--rounds", "30",
            "--warmup", "15",
            "--epochs", "5",
            "--data-size", "1.0",
        ]
    },
    {
        "name": "SleepEDF_mal6",
        "description": "Sleep-EDF + Deceptive Image + 6 malicious",
        "args": [
            "--dataset", "sleep_edf",
            "--attack", "deceptive_image",
            "--clients", "10",
            "--malicious", "6",
            "--rounds", "30",
            "--warmup", "10",
            "--epochs", "3",
            "--data-size", "1.0",
        ]
    },
]


def format_duration(seconds):
    """格式化时间"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}min"
    else:
        return f"{seconds/3600:.1f}h"


def run_experiment(exp, index, total, dry_run=False):
    """运行单个实验"""
    print("\n" + "=" * 60)
    print(f">>> [{index}/{total}] {exp['name']}")
    print(f"    {exp['description']}")
    print("=" * 60)
    
    cmd = [sys.executable, "run.py"] + exp["args"]
    print(f"命令: {' '.join(cmd)}\n")
    
    if dry_run:
        print("[DRY-RUN] 跳过执行")
        return True, 0
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            cmd,
            check=True,
            # 实时输出
        )
        elapsed = time.time() - start_time
        print(f"\n>>> [{index}/{total}] 完成 ✓ (耗时: {format_duration(elapsed)})")
        return True, elapsed
    
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"\n>>> [{index}/{total}] 失败 ✗ (耗时: {format_duration(elapsed)})")
        print(f"    错误码: {e.returncode}")
        return False, elapsed
    
    except KeyboardInterrupt:
        elapsed = time.time() - start_time
        print(f"\n>>> [{index}/{total}] 中断 (耗时: {format_duration(elapsed)})")
        raise


def main():
    parser = argparse.ArgumentParser(description="NRET 批量实验运行器")
    parser.add_argument("--start", type=int, default=1,
                        help="从第几个实验开始 (默认: 1)")
    parser.add_argument("--only", type=int, nargs="+",
                        help="只运行指定的实验编号")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印命令，不实际执行")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="某个实验失败后继续运行下一个")
    parser.add_argument("--list", action="store_true",
                        help="列出所有实验")
    
    args = parser.parse_args()
    
    # 列出实验
    if args.list:
        print("\n可用实验列表:")
        print("-" * 60)
        for i, exp in enumerate(EXPERIMENTS, 1):
            print(f"  {i}. {exp['name']}")
            print(f"     {exp['description']}")
        print()
        return
    
    # 确定要运行的实验
    if args.only:
        indices = [i - 1 for i in args.only if 1 <= i <= len(EXPERIMENTS)]
    else:
        indices = list(range(args.start - 1, len(EXPERIMENTS)))
    
    if not indices:
        print("没有要运行的实验")
        return
    
    total = len(indices)
    
    print("=" * 60)
    print("NRET 批量实验运行器")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"计划运行: {total} 个实验")
    print("=" * 60)
    
    # 运行实验
    results = []
    total_start = time.time()
    
    try:
        for count, idx in enumerate(indices, 1):
            exp = EXPERIMENTS[idx]
            success, elapsed = run_experiment(exp, count, total, args.dry_run)
            results.append({
                "name": exp["name"],
                "success": success,
                "elapsed": elapsed
            })
            
            if not success and not args.continue_on_error:
                print("\n实验失败，停止运行。使用 --continue-on-error 可继续运行后续实验")
                break
    
    except KeyboardInterrupt:
        print("\n\n用户中断，停止运行")
    
    # 打印汇总
    total_elapsed = time.time() - total_start
    
    print("\n")
    print("=" * 60)
    print("实验汇总")
    print("=" * 60)
    
    success_count = sum(1 for r in results if r["success"])
    
    for r in results:
        status = "✓" if r["success"] else "✗"
        print(f"  {status} {r['name']}: {format_duration(r['elapsed'])}")
    
    print("-" * 60)
    print(f"成功: {success_count}/{len(results)}")
    print(f"总耗时: {format_duration(total_elapsed)}")
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
