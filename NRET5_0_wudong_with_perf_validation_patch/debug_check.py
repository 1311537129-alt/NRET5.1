import sys
import os

print(f"当前工作目录: {os.getcwd()}")
sys.path.append(os.getcwd())

print("\n=== 检查 1: 文件是否存在 ===")
files = [
    "data/sleep_data.py",
    "models/factory.py",
    "experiments/runner.py"
]
for f in files:
    if os.path.exists(f):
        print(f"✅ 文件存在: {f}")
    else:
        print(f"❌ 文件缺失: {f}")

print("\n=== 检查 2: 尝试直接导入 (暴露隐藏 Bug) ===")

print("1. 正在导入 models.factory ...")
try:
    from models import factory
    print("   ✅ models.factory 导入成功")
except Exception as e:
    print(f"   ❌ models.factory 崩溃! 原因:\n{e}")

print("\n2. 正在导入 data.sleep_data ...")
try:
    from data import sleep_data
    print("   ✅ data.sleep_data 导入成功")
except Exception as e:
    print(f"   ❌ data.sleep_data 崩溃! 原因:\n{e}")

print("\n3. 正在导入 experiments.runner ...")
try:
    from experiments import runner
    print("   ✅ experiments.runner 导入成功")
except Exception as e:
    print(f"   ❌ experiments.runner 崩溃! 原因:\n{e}")