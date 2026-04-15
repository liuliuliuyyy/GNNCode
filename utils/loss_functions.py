"""
loss_functions.py — 自定义复合损失函数
包含：
  1. MAE 损失（基础）
  2. 平滑损失 L_smooth（惩罚非谐振区域的高曲率波动）
  3. 振荡损失 L_osc（惩罚高频振荡 / 符号变化）
  4. 谐振损失 L_resonance（对谐振区域加权，提升局部拟合精度）

总损失: L = L_mae + λ1·L_smooth + λ2·L_osc + λ3·L_resonance
"""

import torch
import torch.nn.functional as F


# ============================================================
#  二阶导数（中心差分）
# ============================================================

def _second_derivative(y):
    """
    使用中心差分计算一维信号的二阶导数近似。

    Args:
        y: Tensor, shape [..., N]，最后一个维度为频率轴

    Returns:
        d2y: Tensor, 同形状，首尾两个点置零
    """
    d2y = torch.zeros_like(y)
    # 中心差分: d²y/dx² ≈ y[i+1] - 2*y[i] + y[i-1]
    d2y[..., 1:-1] = y[..., 2:] - 2 * y[..., 1:-1] + y[..., :-2]
    return d2y


# ============================================================
#  平滑损失
# ============================================================

def compute_smooth_loss(pred, threshold=2.0):
    """
    平滑损失：惩罚预测曲线中非谐振区域的波动。

    仅对二阶导数绝对值 ≤ threshold 的位置（平滑区域）施加惩罚，
    谐振区域（二阶导数大）不受此损失约束。

    L_smooth = mean( M_smooth * (d²y/dx²)² )
    M_smooth[i] = 1 if |d²y/dx²[i]| ≤ threshold, else 0

    Args:
        pred:      Tensor [batch, freq_points, 4]
        threshold: 平滑区域的二阶导数阈值 τ_smooth

    Returns:
        标量损失值
    """
    d2y = _second_derivative(pred)

    # 平滑区域掩码（二阶导数较小的地方应该更光滑）
    smooth_mask = (torch.abs(d2y) <= threshold).float()

    loss = torch.mean(smooth_mask * (d2y ** 2))
    return loss


# ============================================================
#  振荡损失
# ============================================================

def compute_oscillation_loss(pred):
    """
    振荡损失：惩罚曲线中的高频振荡。

    通过检测相邻差分的符号变化次数来衡量振荡程度。
    符号变化越多 → 振荡越剧烈 → 损失越大。

    Args:
        pred: Tensor [batch, freq_points, 4]

    Returns:
        标量损失值
    """
    # 一阶差分
    diff = pred[..., 1:] - pred[..., :-1]
    # 相邻差分符号相反 → 存在振荡
    sign_changes = (diff[..., 1:] * diff[..., :-1] < 0).float()
    return torch.mean(sign_changes)


# ============================================================
#  谐振损失
# ============================================================

def compute_resonance_loss(pred, target):
    """
    谐振损失：在谐振区域（局部极小值点附近 ±1GHz）增加权重。

    检测 target 曲线中的局部极小值点，并将其周围的误差权重放大，
    使模型更精确地拟合谐振频率和谐振深度。

    采用加权 MAE 计算。

    Args:
        pred:   Tensor [batch, freq_points, 4]
        target: Tensor [batch, freq_points, 4]

    Returns:
        标量损失值
    """
    batch_size, freq_points, n_params = target.shape
    weights = torch.ones_like(target)

    for b in range(batch_size):
        for ch in range(n_params):
            y = target[b, :, ch]

            # 检测局部极小值：y[i] 同时小于左右邻居
            if freq_points < 3:
                continue
            is_min = (y[1:-1] < y[:-2]) & (y[1:-1] < y[2:])
            min_indices = torch.where(is_min)[0] + 1  # 偏移回原始索引

            # 对每个极小值点，将 ±1GHz 范围内的权重放大
            # 假设频点均匀分布，1GHz ≈ freq_points / 频带宽度 个点
            # 这里用固定窗口宽度 5（可根据实际频率间隔调整）
            half_window = 5
            for idx in min_indices:
                start = max(0, idx.item() - half_window)
                end = min(freq_points, idx.item() + half_window + 1)
                weights[b, start:end, ch] = 5.0  # 谐振区域权重 ×5

    # 加权 MAE
    loss = torch.mean(weights * torch.abs(pred - target))
    return loss


# ============================================================
#  复合损失函数（总入口）
# ============================================================

def custom_loss(pred, target, lambda_smooth=0.1, lambda_osc=0.1,
                lambda_resonance=0.5, smooth_threshold=2.0):
    """
    复合损失函数，融合多个子损失项。

    L = L_mae + λ1·L_smooth + λ2·L_osc + λ3·L_resonance

    Args:
        pred:             模型预测值 [batch, output_dim]（展平的 S 参数）
        target:           真实标签   [batch, output_dim]（展平的 S 参数）
        lambda_smooth:    平滑损失权重
        lambda_osc:       振荡损失权重
        lambda_resonance: 谐振损失权重
        smooth_threshold: 平滑区域二阶导数阈值

    Returns:
        total_loss: 标量
        loss_dict:  各子损失的字典（用于日志）
    """
    batch_size = pred.shape[0]

    # 将展平的输出重塑为 [batch, freq_points, 4]
    assert pred.shape == target.shape, \
        f"pred 和 target 形状不匹配: {pred.shape} vs {target.shape}"
    n_values = pred.shape[1]
    freq_points = n_values // 4
    pred_3d = pred.view(batch_size, freq_points, 4)
    target_3d = target.view(batch_size, freq_points, 4)

    # 1. MAE 损失（基础项）
    L_mae = F.l1_loss(pred_3d, target_3d)

    # 2. 平滑损失
    L_smooth = compute_smooth_loss(pred_3d, threshold=smooth_threshold)

    # 3. 振荡损失
    L_osc = compute_oscillation_loss(pred_3d)

    # 4. 谐振损失
    L_resonance = compute_resonance_loss(pred_3d, target_3d)

    # 加权求和
    total_loss = (L_mae
                  + lambda_smooth * L_smooth
                  + lambda_osc * L_osc
                  + lambda_resonance * L_resonance)

    loss_dict = {
        "mae": L_mae.item(),
        "smooth": L_smooth.item(),
        "oscillation": L_osc.item(),
        "resonance": L_resonance.item(),
        "total": total_loss.item(),
    }

    return total_loss, loss_dict
