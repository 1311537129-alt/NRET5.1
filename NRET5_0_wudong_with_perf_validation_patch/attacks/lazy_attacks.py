"""
偷懒攻击模块
实现四种高级偷懒攻击:
1. Real Replay: 重放上一轮更新
2. Partial Training: 部分训练
3. Plausible: 高斯伪装
4. Deceptive Synthetic: 使用TimesFM/Chronos生成fake dataset训练
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import copy
from typing import Optional, List, Tuple, Callable, Union
from abc import ABC, abstractmethod


# ============================================================================
# Forecaster Models (TimesFM / Chronos)
# ============================================================================

class BaseForecaster(ABC):
    """时序预测模型基类"""
    
    @abstractmethod
    def __call__(self, context: np.ndarray, prediction_horizon: int) -> np.ndarray:
        pass


class MockTimesFM(BaseForecaster):
    """
    Mock TimesFM forecaster
    实际使用时替换为: from timesfm import TimesFM
    """
    def __init__(self, model_size: str = "200M"):
        self.model_size = model_size
    
    def __call__(self, context: np.ndarray, prediction_horizon: int) -> np.ndarray:
        prediction = np.zeros(prediction_horizon)
        
        if len(context) > 0:
            mean_val = context.mean()
            std_val = context.std() + 1e-8
            
            t = np.arange(prediction_horizon)
            trend = mean_val + 0.01 * t * np.sign(np.random.randn())
            seasonal = 0.3 * std_val * np.sin(2 * np.pi * t / prediction_horizon)
            noise = 0.1 * std_val * np.random.randn(prediction_horizon)
            
            prediction = trend + seasonal + noise
        
        return prediction.astype(np.float32)


class MockChronos(BaseForecaster):
    """
    Mock Chronos forecaster
    实际使用时替换为: from chronos import ChronosPipeline
    """
    def __init__(self, model_size: str = "bolt_small"):
        self.model_size = model_size
    
    def __call__(self, context: np.ndarray, prediction_horizon: int) -> np.ndarray:
        prediction = np.zeros(prediction_horizon)
        
        if len(context) > 0:
            mean_val = context.mean()
            std_val = context.std() + 1e-8
            
            t = np.arange(prediction_horizon)
            p1 = 0.5 * std_val * np.sin(2 * np.pi * t / (prediction_horizon / 2))
            p2 = 0.3 * std_val * np.sin(2 * np.pi * t / (prediction_horizon / 4))
            noise = 0.15 * std_val * np.random.randn(prediction_horizon)
            
            prediction = mean_val + p1 + p2 + noise
        
        return prediction.astype(np.float32)


class RealTimesFM(BaseForecaster):
    """
    真实 TimesFM 包装器
    需要安装: pip install timesfm
    """
    def __init__(self, model_size: str = "200M"):
        try:
            import timesfm
            self.model = timesfm.TimesFM(
                hparams=timesfm.TimesFmHparams(
                    context_length=512,
                    horizon_length=128,
                    model_dims=1024 if "500" in model_size else 512,
                )
            )
            self.model.load_checkpoint()
        except ImportError:
            raise ImportError("请安装 timesfm: pip install timesfm")
    
    def __call__(self, context: np.ndarray, prediction_horizon: int) -> np.ndarray:
        forecast = self.model.forecast([context], horizon=prediction_horizon)
        return forecast[0].astype(np.float32)


class RealChronos(BaseForecaster):
    """
    真实 Chronos 包装器
    需要安装: pip install chronos-forecasting
    """
    def __init__(self, model_size: str = "bolt_small"):
        try:
            from chronos import ChronosPipeline
            import torch
            model_name = f"amazon/chronos-{model_size.replace('_', '-')}"
            self.pipeline = ChronosPipeline.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.float32,
            )
        except ImportError:
            raise ImportError("请安装 chronos: pip install chronos-forecasting")
    
    def __call__(self, context: np.ndarray, prediction_horizon: int) -> np.ndarray:
        import torch
        context_tensor = torch.tensor(context).unsqueeze(0)
        forecast = self.pipeline.predict(context_tensor, prediction_length=prediction_horizon)
        return forecast[0].median(dim=0).values.numpy().astype(np.float32)


def create_forecaster(model_name: str, use_mock: bool = True) -> BaseForecaster:
    """
    创建时序预测模型
    
    Args:
        model_name: 'timesfm_200m', 'timesfm_500m', 'chronos_bolt_small', 'chronos_bolt_base'
        use_mock: 是否使用mock实现 (用于测试)
    """
    if use_mock:
        if 'timesfm' in model_name.lower():
            size = '500M' if '500' in model_name else '200M'
            return MockTimesFM(size)
        elif 'chronos' in model_name.lower():
            size = 'bolt_base' if 'base' in model_name else 'bolt_small'
            return MockChronos(size)
        else:
            raise ValueError(f"未知模型: {model_name}")
    else:
        if 'timesfm' in model_name.lower():
            size = '500M' if '500' in model_name else '200M'
            return RealTimesFM(size)
        elif 'chronos' in model_name.lower():
            size = 'bolt_base' if 'base' in model_name else 'bolt_small'
            return RealChronos(size)
        else:
            raise ValueError(f"未知模型: {model_name}")


# ============================================================================
# Synthetic Data Generator
# ============================================================================

class ChunkedForecastGenerator:
    """
    使用分块预测生成合成时序数据
    
    论文算法:
    1. Z-score 标准化原始信号
    2. 分割成不重叠的 chunk (大小 C)
    3. 对每个 chunk 应用预训练 forecaster (zero-shot)
    4. 拼接预测的 chunks
    5. Z-score 标准化结果
    """
    
    def __init__(self, forecaster: BaseForecaster, chunk_size: int = 64):
        self.forecaster = forecaster
        self.chunk_size = chunk_size
    
    def _z_score_normalize(self, signal: np.ndarray) -> Tuple[np.ndarray, float, float]:
        mu = signal.mean()
        sigma = signal.std() + 1e-8
        normalized = (signal - mu) / sigma
        return normalized, mu, sigma
    
    def generate(self, real_signal: np.ndarray) -> np.ndarray:
        """从真实信号生成合成信号"""
        T = len(real_signal)
        
        # Step 1: Z-score normalize
        x_tilde, _, _ = self._z_score_normalize(real_signal)
        
        # Step 2: Partition into chunks
        num_chunks = T // self.chunk_size
        chunks = [x_tilde[m*self.chunk_size:(m+1)*self.chunk_size] for m in range(num_chunks)]
        
        # Step 3: Apply forecaster to each chunk
        predicted_chunks = [self.forecaster(chunk, self.chunk_size) for chunk in chunks]
        
        # Step 4: Concatenate
        x_synth = np.concatenate(predicted_chunks)[:T]
        
        # Pad if necessary
        if len(x_synth) < T:
            x_synth = np.concatenate([x_synth, np.zeros(T - len(x_synth))])
        
        # Step 5: Z-score normalize
        x_fake, _, _ = self._z_score_normalize(x_synth)
        
        return x_fake.astype(np.float32)


# ============================================================================
# Lazy Attack Base Class
# ============================================================================


class LazyAttack(ABC):
    """偷懒攻击基类"""
    
    @abstractmethod
    def generate_update(self, model: nn.Module, global_weights: dict, 
                       dataloader: DataLoader, epochs: int, **kwargs) -> List[np.ndarray]:
        """生成虚假更新"""
        pass


class ReplayAttack(LazyAttack):
    """
    真实重放攻击 (Real Replay)
    定义: Δw^(t) = Δw^(t-1)
    检测点: 熵增停滞，时序余弦相似度=1
    """
    
    def __init__(self):
        self.prev_update: Optional[np.ndarray] = None
    
    def generate_update(self, model: nn.Module, global_weights: dict,
                       dataloader: DataLoader, epochs: int, 
                       device: str = 'cuda', **kwargs) -> List[np.ndarray]:
        """
        生成重放更新
        - 第一轮: 正常训练并缓存
        - 后续轮次: 重用旧更新
        """
        model.load_state_dict(global_weights)
        initial = torch.cat([p.data.clone().view(-1) for p in model.parameters()]).cpu().numpy()
        
        if self.prev_update is None:
            # 第一轮需要正常训练
            updates_seq = self._normal_training(model, dataloader, epochs, device)
            self.prev_update = updates_seq[-1].copy()
            return updates_seq
        else:
            # 后续轮次重用旧更新
            return [self.prev_update.copy() for _ in range(epochs)]
    
    def _normal_training(self, model: nn.Module, dataloader: DataLoader,
                        epochs: int, device: str) -> List[np.ndarray]:
        """执行正常训练"""
        model.train()
        initial = torch.cat([p.data.clone().view(-1) for p in model.parameters()]).cpu().numpy()
        
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        updates_seq = []
        for _ in range(epochs):
            for x, y in dataloader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
            
            current = torch.cat([p.data.clone().view(-1) for p in model.parameters()]).cpu().numpy()
            updates_seq.append(current - initial)
        
        return updates_seq


class PartialTrainingAttack(LazyAttack):
    """
    部分训练攻击 (Partial Training)
    定义: 只执行极少训练步数
    检测点: 熵增总量不足, 流形距离过短
    """
    
    def __init__(self, partial_epochs: int = 1, max_batches: int = 5):
        self.partial_epochs = partial_epochs
        self.max_batches = max_batches
    
    def generate_update(self, model: nn.Module, global_weights: dict,
                       dataloader: DataLoader, epochs: int,
                       device: str = 'cuda', **kwargs) -> List[np.ndarray]:
        """生成部分训练更新"""
        model.load_state_dict(global_weights)
        model.train()
        initial = torch.cat([p.data.clone().view(-1) for p in model.parameters()]).cpu().numpy()
        
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        updates_seq = []
        
        # 只训练少量epochs和batches
        for ep in range(min(self.partial_epochs, epochs)):
            for batch_idx, (x, y) in enumerate(dataloader):
                if batch_idx >= self.max_batches:
                    break
                
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
            
            current = torch.cat([p.data.clone().view(-1) for p in model.parameters()]).cpu().numpy()
            updates_seq.append(current - initial)
        
        # 填充剩余epochs (假装完成)
        while len(updates_seq) < epochs:
            updates_seq.append(updates_seq[-1].copy())
        
        return updates_seq


class PlausibleAttack(LazyAttack):
    """
    高斯伪装攻击 (Plausible Gaussian)
    定义: Δw ~ N(μ, Σ), μ=上一轮全局更新
    检测点: TE能量分布异常
    """
    
    def __init__(self):
        self.prev_global_weights: Optional[dict] = None
        self.honest_norm_estimate: Optional[float] = None
    
    def update_honest_stats(self, honest_norm: float):
        """更新诚实节点统计量"""
        if self.honest_norm_estimate is None:
            self.honest_norm_estimate = honest_norm
        else:
            self.honest_norm_estimate = 0.3 * honest_norm + 0.7 * self.honest_norm_estimate
    
    def generate_update(self, model: nn.Module, global_weights: dict,
                       dataloader: DataLoader, epochs: int,
                       device: str = 'cuda', **kwargs) -> List[np.ndarray]:
        """生成高斯伪装更新"""
        model.load_state_dict(global_weights)
        initial = torch.cat([p.data.clone().view(-1) for p in model.parameters()]).cpu().numpy()
        
        updates_seq = []
        
        if self.prev_global_weights is not None:
            # 计算全局更新作为均值
            prev_flat = torch.cat([
                self.prev_global_weights[k].view(-1) 
                for k in self.prev_global_weights if 'weight' in k or 'bias' in k
            ]).cpu().numpy()
            curr_flat = torch.cat([
                global_weights[k].view(-1) 
                for k in global_weights if 'weight' in k or 'bias' in k
            ]).cpu().numpy()
            
            mu = curr_flat - prev_flat
            norm = np.linalg.norm(mu)
            sigma = norm / np.sqrt(len(mu)) * 0.5 if norm > 1e-8 else 0.01
        else:
            mu = np.zeros_like(initial)
            sigma = 1.0
        
        for _ in range(epochs):
            noise = np.random.normal(0, sigma, initial.shape)
            fake_update = mu + noise
            
            # 缩放到合理范数
            if self.honest_norm_estimate is not None:
                curr_norm = np.linalg.norm(fake_update)
                if curr_norm > 1e-10:
                    fake_update = fake_update * (self.honest_norm_estimate / curr_norm)
            
            updates_seq.append(fake_update)
        
        # 更新缓存
        self.prev_global_weights = copy.deepcopy(global_weights)
        
        return updates_seq


class DeceptiveSyntheticAttack(LazyAttack):
    """
    Deceptive Synthetic Updates 攻击
    论文: Deceptive Synthetic Updates: Stealth Free-Rider Attack on Model Aggregation in FL
    
    核心思想:
    1. 使用 TimesFM/Chronos 生成 fake dataset (只在初始化时生成一次)
    2. 使用 fake dataset 进行正常本地训练
    3. 产生的更新看起来完全像诚实客户端的更新
    
    检测难点:
    - 更新范数、方向、熵增都与正常训练一致
    - 无法通过 NRET 指纹检测
    - 需要验证数据集质量或模型在真实数据上的性能
    """
    
    def __init__(
        self,
        forecaster_name: str = 'timesfm_200m',
        chunk_size: int = 64,
        use_mock: bool = True,
        real_data: Optional[List[Tuple[np.ndarray, int]]] = None,
        dataloader: Optional[DataLoader] = None
    ):
        """
        Args:
            forecaster_name: 预测模型名称 ('timesfm_200m', 'chronos_bolt_small' 等)
            chunk_size: 分块大小
            use_mock: 是否使用mock模型 (测试用)
            real_data: 真实数据列表 [(signal, label), ...]，用于生成fake data
            dataloader: 或者直接传入dataloader，会自动提取数据
        """
        self.forecaster_name = forecaster_name
        self.chunk_size = chunk_size
        self.use_mock = use_mock
        
        self.forecaster = create_forecaster(forecaster_name, use_mock)
        self.generator = ChunkedForecastGenerator(self.forecaster, chunk_size)
        
        self.fake_dataset: Optional[TensorDataset] = None
        self.fake_dataloader: Optional[DataLoader] = None
        
        # 如果提供了数据，立即生成fake dataset
        if real_data is not None:
            self._generate_fake_dataset_from_list(real_data)
        elif dataloader is not None:
            self._generate_fake_dataset_from_loader(dataloader)
    
    def _generate_fake_dataset_from_list(self, real_data: List[Tuple[np.ndarray, int]]):
        """从数据列表生成fake dataset"""
        fake_signals = []
        labels = []
        
        for signal, label in real_data:
            fake_signal = self.generator.generate(signal)
            fake_signals.append(fake_signal)
            labels.append(label)
        
        # 转换为tensor
        X = torch.tensor(np.stack(fake_signals), dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        
        self.fake_dataset = TensorDataset(X, y)
    
    def _generate_fake_dataset_from_loader(self, dataloader: DataLoader, max_samples: int = 10000):
        """从DataLoader提取数据并生成fake dataset"""
        all_signals = []
        all_labels = []
        
        for batch_x, batch_y in dataloader:
            for i in range(batch_x.size(0)):
                if len(all_signals) >= max_samples:
                    break
                
                # 处理不同形状的输入
                signal = batch_x[i].numpy()
                if signal.ndim > 1:
                    # 如果是图像 (C, H, W) 或多通道，展平处理
                    signal = signal.flatten()
                
                fake_signal = self.generator.generate(signal)
                all_signals.append(fake_signal)
                all_labels.append(batch_y[i].item())
            
            if len(all_signals) >= max_samples:
                break
        
        X = torch.tensor(np.stack(all_signals), dtype=torch.float32)
        y = torch.tensor(all_labels, dtype=torch.long)
        
        self.fake_dataset = TensorDataset(X, y)
    
    def set_real_dataloader(self, dataloader: DataLoader, batch_size: int = 64):
        """
        设置真实数据loader，用于生成fake dataset
        这个方法允许延迟初始化
        """
        if self.fake_dataset is None:
            self._generate_fake_dataset_from_loader(dataloader)
        
        self.fake_dataloader = DataLoader(
            self.fake_dataset,
            batch_size=batch_size,
            shuffle=True
        )
    
    def get_fake_dataloader(self, batch_size: int = 64) -> DataLoader:
        """获取fake data的DataLoader"""
        if self.fake_dataloader is not None:
            return self.fake_dataloader
        
        if self.fake_dataset is None:
            raise ValueError("未初始化fake dataset，请先调用set_real_dataloader()")
        
        self.fake_dataloader = DataLoader(
            self.fake_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        return self.fake_dataloader
    
    def generate_update(self, model: nn.Module, global_weights: dict,
                       dataloader: DataLoader, epochs: int,
                       device: str = 'cuda', **kwargs) -> List[np.ndarray]:
        """
        生成 Deceptive Synthetic 更新
        
        关键区别: 使用 fake_dataloader 代替真实 dataloader 进行训练
        其他完全相同，所以更新看起来是正常的
        """
        # 如果还没有fake dataset，从真实dataloader生成
        if self.fake_dataset is None:
            self.set_real_dataloader(dataloader, batch_size=dataloader.batch_size or 64)
        
        fake_loader = self.get_fake_dataloader(batch_size=dataloader.batch_size or 64)
        
        # 使用fake data进行正常训练
        model.load_state_dict(global_weights)
        model.train()
        initial = torch.cat([p.data.clone().view(-1) for p in model.parameters()]).cpu().numpy()
        
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        updates_seq = []
        for _ in range(epochs):
            for x, y in fake_loader:
                x, y = x.to(device), y.to(device)
                
                # 需要reshape x 以匹配模型输入
                # 如果模型期望图像输入 (B, C, H, W)，需要reshape
                if len(x.shape) == 2:
                    # 假设是展平的信号，尝试reshape
                    # 这里需要根据实际模型调整
                    pass  # 保持原样，让模型处理
                
                optimizer.zero_grad()
                try:
                    loss = criterion(model(x), y)
                    loss.backward()
                    optimizer.step()
                except Exception:
                    # 如果形状不匹配，跳过这个batch
                    continue
            
            current = torch.cat([p.data.clone().view(-1) for p in model.parameters()]).cpu().numpy()
            updates_seq.append(current - initial)
        
        return updates_seq


class ImageDeceptiveSyntheticAttack(LazyAttack):
    """
    针对图像数据的 Deceptive Synthetic Attack
    
    对于 CIFAR-10 等图像数据集:
    1. 将每个通道的像素序列视为时序信号
    2. 使用 forecaster 生成合成像素序列
    3. 重组为图像格式
    """
    
    def __init__(
        self,
        forecaster_name: str = 'timesfm_200m',
        chunk_size: int = 64,
        use_mock: bool = True
    ):
        self.forecaster_name = forecaster_name
        self.chunk_size = chunk_size
        self.use_mock = use_mock
        
        self.forecaster = create_forecaster(forecaster_name, use_mock)
        self.generator = ChunkedForecastGenerator(self.forecaster, chunk_size)
        
        self.fake_dataset: Optional[TensorDataset] = None
        self.fake_dataloader: Optional[DataLoader] = None
        self._initialized = False
    
    def _generate_fake_image(self, image: np.ndarray) -> np.ndarray:
        """
        生成合成图像
        
        Args:
            image: (C, H, W) 格式的图像
        
        Returns:
            同样格式的合成图像
        """
        C, H, W = image.shape
        fake_image = np.zeros_like(image)
        
        for c in range(C):
            # 将每个通道展平为时序信号
            channel_signal = image[c].flatten()
            
            # 生成合成信号
            fake_signal = self.generator.generate(channel_signal)
            
            # 重组为图像格式
            fake_image[c] = fake_signal[:H*W].reshape(H, W)
        
        # 归一化到 [0, 1] 范围
        fake_image = (fake_image - fake_image.min()) / (fake_image.max() - fake_image.min() + 1e-8)
        
        return fake_image.astype(np.float32)
    
    def _generate_fake_dataset_from_loader(self, dataloader: DataLoader, max_samples: int = 5000):
        """从图像DataLoader生成fake dataset"""
        all_images = []
        all_labels = []
        
        print(f"[DeceptiveSynthetic] 生成fake dataset (max {max_samples} samples)...")
        
        for batch_x, batch_y in dataloader:
            for i in range(batch_x.size(0)):
                if len(all_images) >= max_samples:
                    break
                
                image = batch_x[i].numpy()  # (C, H, W)
                fake_image = self._generate_fake_image(image)
                all_images.append(fake_image)
                all_labels.append(batch_y[i].item())
            
            if len(all_images) >= max_samples:
                break
            
            if len(all_images) % 500 == 0:
                print(f"  已生成 {len(all_images)} samples...")
        
        X = torch.tensor(np.stack(all_images), dtype=torch.float32)
        y = torch.tensor(all_labels, dtype=torch.long)
        
        self.fake_dataset = TensorDataset(X, y)
        print(f"[DeceptiveSynthetic] 完成，共 {len(self.fake_dataset)} samples")
    
    def set_real_dataloader(self, dataloader: DataLoader, batch_size: int = 64):
        """设置真实数据loader，用于生成fake dataset"""
        if not self._initialized:
            self._generate_fake_dataset_from_loader(dataloader)
            self._initialized = True
        
        self.fake_dataloader = DataLoader(
            self.fake_dataset,
            batch_size=batch_size,
            shuffle=True
        )
    
    def generate_update(self, model: nn.Module, global_weights: dict,
                       dataloader: DataLoader, epochs: int,
                       device: str = 'cuda', **kwargs) -> List[np.ndarray]:
        """使用fake图像数据进行训练"""
        if not self._initialized:
            batch_size = dataloader.batch_size if hasattr(dataloader, 'batch_size') else 64
            self.set_real_dataloader(dataloader, batch_size)
        
        fake_loader = self.fake_dataloader
        
        model.load_state_dict(global_weights)
        model.train()
        initial = torch.cat([p.data.clone().view(-1) for p in model.parameters()]).cpu().numpy()
        
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        updates_seq = []
        for _ in range(epochs):
            for x, y in fake_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
            
            current = torch.cat([p.data.clone().view(-1) for p in model.parameters()]).cpu().numpy()
            updates_seq.append(current - initial)
        
        return updates_seq


def get_lazy_attack(attack_type: str, **kwargs) -> Optional[LazyAttack]:
    """
    获取偷懒攻击实例
    
    Args:
        attack_type: 攻击类型
            - 'real_replay' / 'replay': 重放攻击
            - 'partial': 部分训练攻击
            - 'plausible' / 'noise': 高斯伪装攻击
            - 'deceptive_synthetic' / 'deceptive': Deceptive Synthetic 攻击
            - 'deceptive_image': 针对图像的 Deceptive Synthetic 攻击
        **kwargs: 传递给攻击类的参数
    
    Returns:
        LazyAttack 实例或 None
    """
    attacks = {
        'real_replay': ReplayAttack,
        'replay': ReplayAttack,
        'partial': PartialTrainingAttack,
        'plausible': PlausibleAttack,
        'noise': PlausibleAttack,
        'deceptive_synthetic': DeceptiveSyntheticAttack,
        'deceptive': DeceptiveSyntheticAttack,
        'deceptive_image': ImageDeceptiveSyntheticAttack,
    }
    
    attack_class = attacks.get(attack_type.lower())
    if attack_class is None:
        return None
    
    # 过滤kwargs，只传递攻击类接受的参数
    import inspect
    sig = inspect.signature(attack_class.__init__)
    valid_params = set(sig.parameters.keys()) - {'self'}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
    
    return attack_class(**filtered_kwargs)
