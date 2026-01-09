"""
NRET Federated Learning Defense Framework
==========================================
模块化的联邦学习后门/偷懒攻击防御框架

版本: v4.3 (基于时序检测的防御)

模块:
- config: 配置管理
- models: 模型定义 (ResNet18, SimpleCNN)
- data: 数据划分 (Non-IID Dirichlet)
- attacks: 攻击实现 (后门、偷懒攻击)
- defense: 防御机制 (NRET、聚类、时序检测)
- fl: 联邦学习核心 (客户端、服务器、聚合)
- utils: 工具函数
- experiments: 实验运行器
"""

__version__ = "4.3.0"
