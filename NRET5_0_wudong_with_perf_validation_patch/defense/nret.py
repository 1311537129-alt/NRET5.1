"""
NRET (Neural Representation Entropy Token) 计算模块
用于生成客户端更新的可验证指纹
"""
import numpy as np
import hashlib
from scipy.stats import entropy
from typing import Dict, List, Tuple, Optional


def compute_te_global(delta_w: np.ndarray, top_frac: float = 0.01) -> float:
    """
    计算全局Top-k能量比 (TE)
    
    Args:
        delta_w: 模型更新向量
        top_frac: top-k比例
    
    Returns:
        Top-k参数能量占总能量的比例
    """
    abs_d = np.abs(delta_w)
    if len(abs_d) == 0:
        return 0.0
    
    k = max(1, int(len(abs_d) * top_frac))
    top_k_sum = np.partition(abs_d, -k)[-k:].sum()
    total_sum = abs_d.sum() + 1e-10
    
    return float(top_k_sum / total_sum)


def compute_te_output(delta_w: np.ndarray, output_indices: Optional[Tuple[int, int]] = None,
                      top_frac: float = 0.1) -> float:
    """
    计算输出层Top-k能量比
    
    Args:
        delta_w: 模型更新向量
        output_indices: 输出层参数索引 (start, end)
        top_frac: top-k比例
    
    Returns:
        输出层Top-k参数能量占输出层总能量的比例
    """
    if output_indices is not None:
        out_params = delta_w[output_indices[0]:output_indices[1]]
    else:
        # 默认最后1290个参数
        out_params = delta_w[-1290:]
    
    if len(out_params) == 0:
        return 0.0
    
    abs_d = np.abs(out_params)
    k = max(1, int(len(abs_d) * top_frac))
    top_k_sum = np.partition(abs_d, -k)[-k:].sum()
    total_sum = abs_d.sum() + 1e-10
    
    return float(top_k_sum / total_sum)


def compute_entropy(delta_w: np.ndarray) -> float:
    """
    计算参数分布的熵
    
    Args:
        delta_w: 模型更新向量
    
    Returns:
        参数分布的Shannon熵 (bits)
    """
    abs_d = np.abs(delta_w) + 1e-10
    p = abs_d / np.sum(abs_d)
    return float(entropy(p, base=2))


def generate_nret(updates_seq: List[np.ndarray], 
                  output_indices: Optional[Tuple[int, int]] = None) -> Tuple[List[Dict], List[str]]:
    """
    生成NRET序列和哈希链
    
    Args:
        updates_seq: 每个epoch的更新序列
        output_indices: 输出层参数索引
    
    Returns:
        nret_seq: NRET特征序列
        hash_chain: 哈希链
    """
    nret_seq = []
    
    for dw in updates_seq:
        te = compute_te_global(dw)
        te_out = compute_te_output(dw, output_indices)
        h = compute_entropy(dw) * (1 - te)  # 加权熵
        
        nret_seq.append({
            'te': te,
            'te_out': te_out,
            'h_weighted': h,
            'delta_w': dw
        })
    
    # 生成哈希链
    hash_chain = []
    prev_hash = '0'
    
    for nret in nret_seq:
        data_str = f"{nret['te']:.10f}{nret['te_out']:.10f}{nret['h_weighted']:.10f}"
        combined = prev_hash + data_str
        curr_hash = hashlib.sha256(combined.encode()).hexdigest()
        hash_chain.append(curr_hash)
        prev_hash = curr_hash
    
    return nret_seq, hash_chain


def compute_fingerprint(nret_seq: List[Dict]) -> np.ndarray:
    """
    从NRET序列计算指纹向量
    
    Args:
        nret_seq: NRET特征序列
    
    Returns:
        6维指纹向量: [avg_h, avg_te, avg_te_out, te_var, h_trend, entropy_growth]
    """
    avg_h = np.mean([n['h_weighted'] for n in nret_seq])
    avg_te = np.mean([n['te'] for n in nret_seq])
    avg_te_out = np.mean([n['te_out'] for n in nret_seq])
    te_var = np.var([n['te'] for n in nret_seq])
    
    h_vals = [n['h_weighted'] for n in nret_seq]
    h_trend = h_vals[-1] - h_vals[0]
    entropy_growth = np.mean(np.diff(h_vals)) if len(h_vals) > 1 else 0.0
    
    return np.array([avg_h, avg_te, avg_te_out, te_var, h_trend, entropy_growth])
