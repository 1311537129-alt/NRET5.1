"""差分隐私工具"""
import numpy as np


class DifferentialPrivacy:
    """差分隐私工具类"""
    
    @staticmethod
    def add_laplace_noise(data: np.ndarray, epsilon: float = 1.0, 
                          sensitivity: float = 1.0) -> np.ndarray:
        """添加拉普拉斯噪声"""
        scale = sensitivity / epsilon
        noise = np.random.laplace(0, scale, data.shape)
        return data + noise
    
    @staticmethod
    def add_gaussian_noise(data: np.ndarray, epsilon: float = 1.0,
                           delta: float = 1e-5, sensitivity: float = 1.0) -> np.ndarray:
        """添加高斯噪声 (满足 (ε, δ)-DP)"""
        sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon
        noise = np.random.normal(0, sigma, data.shape)
        return data + noise
    
    @staticmethod
    def clip_gradient(gradient: np.ndarray, max_norm: float) -> np.ndarray:
        """裁剪梯度范数"""
        norm = np.linalg.norm(gradient)
        if norm > max_norm:
            gradient = gradient * (max_norm / norm)
        return gradient
