"""
inference.py — 推理与可视化程序
功能：
  1. 加载训练好的模型权重
  2. 对单个 / 批量连接器样本进行 S 参数预测
  3. 与真实 S 参数对比可视化（S11 / S21 / S22 / S12 四子图）
"""

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from config import (
    DATA_ROOT, HIDDEN_DIM, NUM_LAYERS, DROPOUT, GNN_TYPE,
    FREQ_RANGE, DEVICE, SAVE_DIR,
)
from data_loader import load_s4p_labels
from model_definition import ConnectorGNN


# ============================================================
#  单样本推理
# ============================================================

def predict_s_parameters(model, graph_data_path, device=None):
    """
    对单个连接器几何进行推理，预测 S 参数。

    Args:
        model:           训练好的 ConnectorGNN 模型
        graph_data_path: graph_data.pt 的路径
        device:          计算设备

    Returns:
        pred: numpy array, shape [freq_points, 4]
              4 列分别为 S11, S21, S22, S12 (dB)
    """
    if device is None:
        device = DEVICE

    # 加载图数据（pt 文件为 dict: {"data": Data, "artifact": ...}）
    loaded = torch.load(graph_data_path, weights_only=False)
    data = loaded["data"] if isinstance(loaded, dict) and "data" in loaded else loaded
    data = data.to(device)

    # 若没有 batch 属性，手动添加（单图推理时需要）
    if not hasattr(data, "batch") or data.batch is None:
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        pred = model(data)  # [1, output_dim]

    # 重塑为 [freq_points, 4]
    pred = pred.cpu().numpy().reshape(-1, 4)
    return pred


# ============================================================
#  可视化
# ============================================================

def visualize_prediction(pred, target, freqs=None, save_path=None, title_prefix=""):
    """
    绘制预测 vs 真实 S 参数对比图（4 个子图）。

    Args:
        pred:         numpy array [freq_points, 4], 预测值
        target:       numpy array [freq_points, 4], 真实值
        freqs:        numpy array [freq_points], 频率轴 (GHz)，若为 None 则用索引
        save_path:    保存路径（None 则仅显示不保存）
        title_prefix: 图标题前缀
    """
    param_names = ["S11", "S21", "S22", "S12"]
    param_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    freq_points = pred.shape[0]
    if freqs is None:
        freqs = np.arange(freq_points)
        xlabel = "频率点索引"
    else:
        xlabel = "频率 (GHz)"

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"{title_prefix}S 参数预测 vs 真实值", fontsize=14, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        ax.plot(freqs, target[:, i], "b-", label="真实值", linewidth=2, alpha=0.8)
        ax.plot(freqs, pred[:, i], "r--", label="预测值", linewidth=2, alpha=0.8)

        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(f"{param_names[i]} (dB)", fontsize=10)
        ax.set_title(f"{param_names[i]} 对比", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # 显示误差统计
        mae_i = np.mean(np.abs(pred[:, i] - target[:, i]))
        ax.text(0.02, 0.02, f"MAE={mae_i:.3f} dB",
                transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"图片已保存至: {save_path}")

    plt.show()


# ============================================================
#  加载模型的便捷函数
# ============================================================

def load_trained_model(model_path, node_feat_dim, output_dim, device=None):
    """
    加载训练好的模型权重。

    Args:
        model_path:    best_model.pt 路径
        node_feat_dim: 节点特征维度
        output_dim:    输出维度 (freq_points * 4)
        device:        计算设备

    Returns:
        model: 加载了权重的 ConnectorGNN 模型
    """
    if device is None:
        device = DEVICE

    model = ConnectorGNN(
        node_feat_dim=node_feat_dim,
        hidden_dim=HIDDEN_DIM,
        output_dim=output_dim,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        gnn_type=GNN_TYPE,
    ).to(device)

    # PyTorch C++ 层不支持中文路径，通过文件对象加载
    with open(str(model_path), "rb") as f:
        model.load_state_dict(torch.load(f, weights_only=True, map_location=device))
    model.eval()
    print(f"模型已加载: {model_path}")
    return model


# ============================================================
#  命令行入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="PCIe 连接器 S 参数推理与可视化"
    )
    parser.add_argument(
        "--model", type=str, default=str(SAVE_DIR / "best_model.pt"),
        help="模型权重文件路径 (默认: checkpoints/best_model.pt)"
    )
    parser.add_argument(
        "--sample_dir", type=str, required=True,
        help="样本文件夹路径（需包含 graph_data.pt 和 .s4p 文件）"
    )
    parser.add_argument(
        "--save_fig", type=str, default=None,
        help="可视化结果保存路径 (如 prediction.png)"
    )
    args = parser.parse_args()

    sample_dir = Path(args.sample_dir)
    graph_path = sample_dir / "graph_data.pt"

    if not graph_path.exists():
        print(f"错误: 找不到 {graph_path}")
        return

    # 从样本推断模型维度
    loaded = torch.load(graph_path, weights_only=False)
    sample_data = loaded["data"] if isinstance(loaded, dict) and "data" in loaded else loaded
    node_feat_dim = sample_data.x.shape[1]

    # 查找 .s4p 文件
    s4p_files = list(sample_dir.glob("*_HFSSDesign1.s4p"))
    has_s4p = len(s4p_files) > 0

    # 推断 output_dim（需要知道频率点数）
    if has_s4p:
        s_params, freqs = load_s4p_labels(str(s4p_files[0]), FREQ_RANGE)
        output_dim = s_params.numel()  # freq_points * 4
    else:
        # 没有 s4p 时，需从已知配置或模型文件推断
        print("警告: 未找到 .s4p 文件，无法确定输出维度和进行对比。")
        print("请确保样本目录包含 *_HFSSDesign1.s4p 文件。")
        return

    # 加载模型
    model = load_trained_model(args.model, node_feat_dim, output_dim)

    # 推理
    print(f"正在对 {sample_dir.name} 进行推理...")
    pred = predict_s_parameters(model, str(graph_path))

    # 可视化
    if has_s4p:
        target = s_params.numpy().reshape(-1, 4)
        visualize_prediction(
            pred, target, freqs=freqs,
            save_path=args.save_fig,
            title_prefix=f"{sample_dir.name}\n"
        )

        # 打印误差
        mae = np.mean(np.abs(pred - target))
        print(f"整体 MAE: {mae:.4f} dB")
        for i, name in enumerate(["S11", "S21", "S22", "S12"]):
            mae_i = np.mean(np.abs(pred[:, i] - target[:, i]))
            print(f"  {name} MAE: {mae_i:.4f} dB")
    else:
        print("预测结果 (dB):")
        print(pred)


if __name__ == "__main__":
    main()
