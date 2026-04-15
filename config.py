"""
config.py — 全局配置文件
定义数据路径、模型超参数、训练参数等所有可配置项
"""

import torch
from pathlib import Path

# ============================================================
#  路径配置
# ============================================================
# GNNCode 所在目录的上一级即为 product_family_data 根目录
PROJECT_ROOT = Path(__file__).resolve().parent            # GNNCode/
DATA_ROOT = PROJECT_ROOT.parent / "product_family_data"   # product_family_data/product_family_data/
INDEX_FILE = "index.csv"                                   # index.csv 位于 DATA_ROOT 下

# 模型保存路径
SAVE_DIR = PROJECT_ROOT / "checkpoints"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
#  模型超参数
# ============================================================
NODE_FEAT_DIM = None     # 将从数据中自动获取
MAX_NODE_FEAT_DIM = 47   # 所有样本中节点特征的最大维度（不足的用零填充）
HIDDEN_DIM = 128         # 隐藏层维度
NUM_LAYERS = 3           # 图卷积层数
DROPOUT = 0.3            # Dropout 比率
GNN_TYPE = "GCN"         # 可选: "GAT", "GCN", "GraphSAGE"（CPU 建议用 GCN）

# ============================================================
#  训练参数
# ============================================================
BATCH_SIZE = 4
EPOCHS = 200
LEARNING_RATE = 1e-3     # 恢复较高学习率，配合 cosine 退火
WEIGHT_DECAY = 1e-5      # L2 正则化
EARLY_STOP_PATIENCE = 999  # 不触发早停，跑满全部 epoch

# ============================================================
#  频段设置（重点频段）
# ============================================================
FREQ_RANGE = [36, 48]     # GHz，训练时只使用此频段
NUM_FREQ_POINTS = None    # 将从 s4p 文件自动获取

# ============================================================
#  损失函数权重
# ============================================================
LAMBDA_SMOOTH = 0.1       # 平滑损失权重
LAMBDA_OSC = 0.1          # 振荡损失权重
LAMBDA_RESONANCE = 0.5    # 谐振损失权重
SMOOTH_THRESHOLD = 2.0    # 平滑损失中二阶导数的阈值 τ_smooth

# ============================================================
#  数据集划分（按时间排序后的固定数量）
# ============================================================
TRAIN_SIZE = 140
VAL_SIZE = 30
TEST_SIZE = 31            # 剩余全部给测试集

# ============================================================
#  设备与随机种子
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_SEED = 42
