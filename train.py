"""
train.py — 训练主程序
完整训练流程：
  1. 加载数据集 → 按时间划分 → 创建 DataLoader
  2. 初始化 GNN 模型
  3. 训练循环（含验证、学习率调度、早停、模型保存）
  4. 训练结束后在测试集上评估
"""

import math
import io
import os
import sys
import time
import random
import numpy as np
import torch


def _print_bar(phase, current, total, loss, bar_len=20):
    """在同一行打印可视化进度条（ANSI 清行 + 纯 ASCII 字符）"""
    filled = int(bar_len * current / total)
    bar = "#" * filled + "-" * (bar_len - filled)
    pct = 100 * current // total
    line = f"  {phase} [{bar}] {current}/{total} {pct}% loss={loss:.4f}"
    sys.stdout.write(f"\033[2K\r{line}")
    sys.stdout.flush()

# 项目内模块
from config import (
    DATA_ROOT, HIDDEN_DIM, NUM_LAYERS, DROPOUT, GNN_TYPE,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY, EARLY_STOP_PATIENCE,
    FREQ_RANGE, LAMBDA_SMOOTH, LAMBDA_OSC, LAMBDA_RESONANCE, SMOOTH_THRESHOLD,
    TRAIN_SIZE, VAL_SIZE, DEVICE, RANDOM_SEED, SAVE_DIR, MAX_NODE_FEAT_DIM,
)
from data_loader import create_dataloaders
from model_definition import ConnectorGNN
from utils.loss_functions import custom_loss
from utils.evaluation import evaluate_model


# ============================================================
#  可复现性：固定随机种子
# ============================================================

def set_seed(seed):
    """设置全局随机种子，保证实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
#  训练一个 epoch
# ============================================================

def train_one_epoch(model, loader, optimizer, device):
    """
    训练一个 epoch，返回平均损失和子损失字典。
    """
    model.train()
    total_loss = 0.0
    loss_accum = {"mae": 0, "smooth": 0, "oscillation": 0, "resonance": 0}
    n_batches = 0

    total_batches = len(loader)
    for i, batch in enumerate(loader, 1):
        batch = batch.to(device)
        optimizer.zero_grad()

        pred = model(batch)  # [batch_size, output_dim]
        # PyG 会将一维 y 沿 dim0 拼接，需要重塑为 [batch_size, output_dim]
        target = batch.y.view(pred.shape[0], -1)

        loss, loss_dict = custom_loss(
            pred, target,
            lambda_smooth=LAMBDA_SMOOTH,
            lambda_osc=LAMBDA_OSC,
            lambda_resonance=LAMBDA_RESONANCE,
            smooth_threshold=SMOOTH_THRESHOLD,
        )

        loss.backward()
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        for k in loss_accum:
            loss_accum[k] += loss_dict.get(k, 0)
        n_batches += 1
        _print_bar("训练", i, total_batches, loss.item())

    print()  # 换行
    avg_loss = total_loss / max(n_batches, 1)
    avg_sub = {k: v / max(n_batches, 1) for k, v in loss_accum.items()}
    return avg_loss, avg_sub


# ============================================================
#  验证
# ============================================================

@torch.no_grad()
def validate(model, loader, device):
    """
    在验证集上计算损失，返回平均损失。
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0

    total_batches = len(loader)
    for i, batch in enumerate(loader, 1):
        batch = batch.to(device)
        pred = model(batch)
        target = batch.y.view(pred.shape[0], -1)

        loss, _ = custom_loss(
            pred, target,
            lambda_smooth=LAMBDA_SMOOTH,
            lambda_osc=LAMBDA_OSC,
            lambda_resonance=LAMBDA_RESONANCE,
            smooth_threshold=SMOOTH_THRESHOLD,
        )
        total_loss += loss.item()
        n_batches += 1
        _print_bar("验证", i, total_batches, loss.item())

    print()  # 换行
    return total_loss / max(n_batches, 1)


# ============================================================
#  主训练流程
# ============================================================

def main():
    set_seed(RANDOM_SEED)
    print(f"使用设备: {DEVICE}")
    print(f"数据目录: {DATA_ROOT}")
    print(f"频段范围: {FREQ_RANGE} GHz")
    print(f"GNN 类型: {GNN_TYPE}, 隐藏维度: {HIDDEN_DIM}, 层数: {NUM_LAYERS}")
    print("=" * 60)

    # ---- 1. 加载数据 ----
    print("[1/6] 加载数据集...")
    train_loader, val_loader, test_loader, dataset = create_dataloaders(
        root_dir=str(DATA_ROOT),
        freq_range=FREQ_RANGE,
        batch_size=BATCH_SIZE,
        train_size=TRAIN_SIZE,
        val_size=VAL_SIZE,
        max_x_dim=MAX_NODE_FEAT_DIM,
    )

    # ---- 2. 从第一个样本推断维度 ----
    sample = dataset[0]
    node_feat_dim = dataset._max_x_dim  # 使用统一后的最大节点特征维度
    output_dim = sample.y.shape[0]  # freq_points * 4（已展平）
    freq_points = output_dim // 4

    print(f"[2/6] 数据维度 — 节点特征: {node_feat_dim}, "
          f"频率点数: {freq_points}, 输出维度: {output_dim}")

    # ---- 3. 初始化模型 ----
    model = ConnectorGNN(
        node_feat_dim=node_feat_dim,
        hidden_dim=HIDDEN_DIM,
        output_dim=output_dim,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        gnn_type=GNN_TYPE,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[3/6] 模型参数量: {total_params:,}")

    # ---- 4. 优化器与学习率调度器 ----
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    # Cosine 退火 + 线性 warmup
    warmup_epochs = 5
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs  # 线性 warmup
        progress = (epoch - warmup_epochs) / max(EPOCHS - warmup_epochs, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))  # cosine 退火

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- 5. 训练循环 ----
    # 自动递增日志文件序号
    log_idx = 1
    while (SAVE_DIR / f"train_log{log_idx}.txt").exists():
        log_idx += 1
    log_path = SAVE_DIR / f"train_log{log_idx}.txt"
    log_file = open(str(log_path), "w", encoding="utf-8")
    def log(msg):
        """同时输出到终端和日志文件"""
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"[4/6] 开始训练，共 {EPOCHS} 个 epoch...")
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_path = SAVE_DIR / "best_model.pt"
    SAVE_DIR.mkdir(parents=True, exist_ok=True)  # 确保保存目录存在

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        # 训练
        train_loss, train_sub = train_one_epoch(model, train_loader, optimizer, DEVICE)

        # 验证
        val_loss = validate(model, val_loader, DEVICE)

        # 学习率调度
        scheduler.step()

        epoch_time = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        # 打印日志
        log(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} "
            f"(MAE={train_sub['mae']:.4f}, Smooth={train_sub['smooth']:.4f}, "
            f"Osc={train_sub['oscillation']:.4f}, Res={train_sub['resonance']:.4f}) | "
            f"Val Loss: {val_loss:.4f} | "
            f"LR: {current_lr:.6f} | "
            f"Time: {epoch_time:.1f}s"
        )

        # 保存最优模型 & 早停判断
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(str(SAVE_DIR), exist_ok=True)
            # PyTorch C++ 层不支持中文路径，通过 BytesIO 中转保存
            buf = io.BytesIO()
            torch.save(model.state_dict(), buf)
            with open(str(best_model_path), "wb") as f:
                f.write(buf.getvalue())
            patience_counter = 0
            log(f"  ✓ 验证损失下降，模型已保存至 {best_model_path}")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                log(f"\n早停触发！连续 {EARLY_STOP_PATIENCE} 个 epoch 验证损失未改善。")
                break

    log("=" * 60)

    # ---- 6. 测试集评估 ----
    log("[5/6] 加载最优模型，在测试集上评估...")
    with open(str(best_model_path), "rb") as f:
        state_dict = torch.load(f, weights_only=True)
    model.load_state_dict(state_dict)

    test_metrics = evaluate_model(model, test_loader, DEVICE)
    log("[6/6] 测试集结果:")
    for name, value in test_metrics.items():
        log(f"  {name}: {value:.6f}")

    log(f"\n训练完成！最优模型保存在: {best_model_path}")
    log(f"训练日志保存在: {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
