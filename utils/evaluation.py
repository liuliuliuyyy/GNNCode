"""
evaluation.py — 模型评估指标
包含：
  1. 平均相对误差 (MRE)
  2. 谐振区域指标
  3. 完整模型评估函数
"""

import torch
import torch.nn.functional as F


# ============================================================
#  评估指标
# ============================================================

def mean_relative_error(pred, target, epsilon=5.0):
    """
    平均相对误差（MRE）。

    公式: MRE = (1/n) * Σ |pred - target| / (|target| + ε)

    分母加 ε=5 避免分母为零（S 参数 dB 值可能接近 0）。

    Args:
        pred:    Tensor, 预测值
        target:  Tensor, 真实值
        epsilon: 分母平滑项

    Returns:
        标量 MRE 值 (float)
    """
    relative_err = torch.abs(pred - target) / (torch.abs(target) + epsilon)
    return torch.mean(relative_err).item()


def resonance_mae(pred, target, window=5):
    """
    谐振区域的 MAE。

    检测 target 中的局部极小值点，计算其 ±window 范围内的平均绝对误差。

    Args:
        pred:   Tensor [batch, freq_points, 4]
        target: Tensor [batch, freq_points, 4]
        window: 谐振区域的半窗口大小

    Returns:
        谐振区域 MAE (float)，若无谐振区域则返回 0
    """
    batch_size, freq_points, n_params = target.shape
    resonance_errors = []

    for b in range(batch_size):
        for ch in range(n_params):
            y = target[b, :, ch]
            if freq_points < 3:
                continue

            # 检测局部极小值
            is_min = (y[1:-1] < y[:-2]) & (y[1:-1] < y[2:])
            min_indices = torch.where(is_min)[0] + 1

            for idx in min_indices:
                start = max(0, idx.item() - window)
                end = min(freq_points, idx.item() + window + 1)
                err = torch.abs(pred[b, start:end, ch] - target[b, start:end, ch])
                resonance_errors.append(err.mean().item())

    if len(resonance_errors) == 0:
        return 0.0
    return sum(resonance_errors) / len(resonance_errors)


# ============================================================
#  完整评估函数
# ============================================================

@torch.no_grad()
def evaluate_model(model, dataloader, device):
    """
    在给定数据集上评估模型，返回多个指标。

    Args:
        model:      训练好的 GNN 模型
        dataloader: PyG DataLoader
        device:     计算设备

    Returns:
        metrics: dict，包含以下键:
            - mean_relative_error: 平均相对误差
            - MAE:                 平均绝对误差
            - RMSE:                均方根误差
            - resonance_MAE:       谐振区域 MAE
    """
    model.eval()
    all_preds = []
    all_targets = []

    for batch in dataloader:
        batch = batch.to(device)
        pred = model(batch)            # [batch_size, output_dim]
        target = batch.y.view(pred.shape[0], -1)
        all_preds.append(pred.cpu())
        all_targets.append(target.cpu())

    all_preds = torch.cat(all_preds, dim=0)     # [N, output_dim]
    all_targets = torch.cat(all_targets, dim=0)  # [N, output_dim]

    # 基础指标
    mre = mean_relative_error(all_preds, all_targets)
    mae = F.l1_loss(all_preds, all_targets).item()
    rmse = torch.sqrt(F.mse_loss(all_preds, all_targets)).item()

    # 谐振区域指标（需要重塑为 3D）
    freq_points = all_preds.shape[1] // 4
    preds_3d = all_preds.view(-1, freq_points, 4)
    targets_3d = all_targets.view(-1, freq_points, 4)
    res_mae = resonance_mae(preds_3d, targets_3d)

    metrics = {
        "mean_relative_error": mre,
        "MAE": mae,
        "RMSE": rmse,
        "resonance_MAE": res_mae,
    }
    return metrics
