"""
data_loader.py — 数据加载模块
功能：
  1. 读取 index.csv，定位每个样本的 graph_data.pt 和 .s4p 文件
  2. 从 .s4p 提取 S 参数作为训练标签 y
  3. 支持频段筛选
  4. 按日期排序划分 train / val / test
"""

import re
import numpy as np
import pandas as pd
import torch
from pathlib import Path

import skrf as rf
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader


# ============================================================
#  路径解析辅助函数
# ============================================================

def _resolve_sample_dir(root_dir: Path, nodes_csv_field: str) -> Path:
    """
    从 index.csv 的 nodes_csv 列解析出实际的样本文件夹路径。

    index.csv 中的路径格式为:
        data/PCIe_XXX_US_20250620/PCIe_XXX_nodes.csv
    但文件系统中没有 data/ 子目录，样本文件夹直接位于 root_dir 下:
        <root_dir>/PCIe_XXX_US_20250620/

    因此需要去掉 'data/' 前缀，只取文件夹名。
    """
    rel = Path(nodes_csv_field)
    # rel 形如 data/PCIe_XXX/PCIe_XXX_nodes.csv，取第二级目录名
    folder_name = rel.parts[1] if len(rel.parts) >= 2 else rel.parts[0]
    return root_dir / folder_name


def _resolve_s4p_path(sample_dir: Path, s4p_field: str) -> Path:
    """
    从 index.csv 的 s4p_path 列解析出实际的 .s4p 文件路径。

    index.csv 中的路径格式为:
        s4p/PCIe_XXX_HFSSDesign1.s4p
    实际 .s4p 文件位于样本文件夹内:
        <sample_dir>/PCIe_XXX_HFSSDesign1.s4p
    """
    s4p_filename = Path(s4p_field).name
    return sample_dir / s4p_filename


# ============================================================
#  S 参数标签提取
# ============================================================

def load_s4p_labels(s4p_path: str, freq_range=None):
    """
    从 .s4p Touchstone 文件中提取 S 参数标签。

    Args:
        s4p_path:   .s4p 文件的完整路径
        freq_range: 可选，[fmin, fmax] (GHz)，只保留该频段的数据

    Returns:
        s_params: Tensor, shape [freq_points, 4]
                  4 列分别为 S11, S21, S22, S12 (dB)
        freqs:    numpy array, 对应频率点 (GHz)
    """
    ntw = rf.Network(str(s4p_path))

    # 提取 4 个关键 S 参数 (dB)
    s11 = ntw.s_db[:, 0, 0]  # 回波损耗（端口1）
    s21 = ntw.s_db[:, 1, 0]  # 插入损耗（端口1→端口2）
    s22 = ntw.s_db[:, 1, 1]  # 回波损耗（端口2）
    s12 = ntw.s_db[:, 0, 1]  # 插入损耗（端口2→端口1）

    freqs = ntw.frequency.f / 1e9  # Hz → GHz

    # 频段筛选
    if freq_range is not None:
        fmin, fmax = freq_range
        mask = (freqs >= fmin) & (freqs <= fmax)
        s11, s21, s22, s12 = s11[mask], s21[mask], s22[mask], s12[mask]
        freqs = freqs[mask]

    # 堆叠为 [freq_points, 4]
    s_params = np.stack([s11, s21, s22, s12], axis=1)
    return torch.tensor(s_params, dtype=torch.float32), freqs


# ============================================================
#  PyG Dataset
# ============================================================

class ConnectorDataset(Dataset):
    """
    PCIe 连接器图数据集。

    每个样本由以下部分组成：
      - graph_data.pt : 预处理好的 PyG Data 对象（含 x, edge_index, edge_attr）
      - *_HFSSDesign1.s4p : S 参数仿真结果，作为训练标签 y

    参数:
        root_dir:   product_family_data 目录的路径
        freq_range: 可选，[fmin, fmax] (GHz)，只保留指定频段
    """

    def __init__(self, root_dir, freq_range=None, max_x_dim=47,
                 transform=None, pre_transform=None):
        self.root_dir = Path(root_dir)
        self.freq_range = freq_range

        # 读取索引文件
        self.index_df = pd.read_csv(self.root_dir / "index.csv")

        # 预先验证：过滤掉缺失 graph_data.pt 或 .s4p 的样本
        valid_mask = []
        for i, row in self.index_df.iterrows():
            sample_dir = _resolve_sample_dir(self.root_dir, row["nodes_csv"])
            s4p_path = _resolve_s4p_path(sample_dir, row["s4p_path"])
            graph_path = sample_dir / "graph_data.pt"
            valid_mask.append(graph_path.exists() and s4p_path.exists())

        self.index_df = self.index_df[valid_mask].reset_index(drop=True)
        print(f"[ConnectorDataset] 有效样本数: {len(self.index_df)}")

        # 节点特征的统一维度（不同样本 x 维度可能不同，不足的用零填充）
        # 优先使用外部传入的值，避免慢速全量扫描
        self._max_x_dim = max_x_dim
        print(f"[ConnectorDataset] 统一节点特征维度: {self._max_x_dim}")

        super().__init__(str(self.root_dir), transform, pre_transform)

    def len(self):
        return len(self.index_df)

    def get(self, idx):
        row = self.index_df.iloc[idx]

        # 1. 解析样本目录路径
        sample_dir = _resolve_sample_dir(self.root_dir, row["nodes_csv"])

        # 2. 加载预处理好的图数据
        #    graph_data.pt 存储为 dict: {"data": Data(...), "artifact": {...}}
        graph_path = sample_dir / "graph_data.pt"
        loaded = torch.load(graph_path, weights_only=False)
        data = loaded["data"] if isinstance(loaded, dict) and "data" in loaded else loaded

        # 2.5 统一节点特征维度：不足的用零填充到 _max_x_dim
        if data.x.shape[1] < self._max_x_dim:
            pad_size = self._max_x_dim - data.x.shape[1]
            data.x = torch.cat([
                data.x,
                torch.zeros(data.x.shape[0], pad_size, dtype=data.x.dtype)
            ], dim=1)

        # 3. 从 .s4p 文件提取 S 参数标签
        s4p_path = _resolve_s4p_path(sample_dir, row["s4p_path"])
        s_params, _ = load_s4p_labels(str(s4p_path), self.freq_range)

        # 4. 将标签展平为一维向量 [freq_points * 4]，方便模型输出对齐
        data.y = s_params.view(-1)

        # 5. 记录样本名称（用于调试 / 可视化）
        data.sample_name = sample_dir.name

        return data


# ============================================================
#  数据集按时间划分
# ============================================================

def _extract_date(folder_name: str) -> str:
    """
    从样本文件夹名称中提取日期字段。
    名称格式: PCIe_<系列>_<变体>_..._<日期>
    日期为最后一个纯数字段（8位，如 20250620）。
    """
    parts = folder_name.split("_")
    # 从后往前找第一个 8 位纯数字
    for part in reversed(parts):
        if re.fullmatch(r"\d{8}", part):
            return part
    # 兜底：返回整个名称（确保排序不会崩溃）
    return folder_name


def split_dataset_by_time(dataset, train_size=140, val_size=30, test_size=None):
    """
    按样本文件夹名称中的日期排序，按固定数量划分 train / val / test。

    Args:
        dataset:    ConnectorDataset 实例
        train_size: 训练集样本数
        val_size:   验证集样本数
        test_size:  测试集样本数（None 表示取剩余全部）

    Returns:
        train_indices, val_indices, test_indices: 各自的样本下标数组
    """
    # 提取每个样本对应的日期
    dates = []
    for i in range(len(dataset)):
        row = dataset.index_df.iloc[i]
        sample_dir = _resolve_sample_dir(dataset.root_dir, row["nodes_csv"])
        dates.append(_extract_date(sample_dir.name))

    # 按日期升序排列
    sorted_indices = np.argsort(dates)

    n = len(sorted_indices)
    train_end = min(train_size, n)
    val_end = min(train_end + val_size, n)

    train_indices = sorted_indices[:train_end]
    val_indices = sorted_indices[train_end:val_end]
    test_indices = sorted_indices[val_end:]  # 剩余全部作为测试集

    print(f"[数据划分] 训练: {len(train_indices)}, 验证: {len(val_indices)}, 测试: {len(test_indices)}")
    return train_indices, val_indices, test_indices


# ============================================================
#  便捷函数：创建 DataLoader
# ============================================================

def create_dataloaders(root_dir, freq_range=None, batch_size=8,
                       train_size=140, val_size=30, max_x_dim=47):
    """
    一步到位：加载数据集 → 划分 → 返回三个 DataLoader。

    Returns:
        train_loader, val_loader, test_loader, dataset
    """
    dataset = ConnectorDataset(root_dir, freq_range=freq_range, max_x_dim=max_x_dim)

    train_idx, val_idx, test_idx = split_dataset_by_time(
        dataset, train_size=train_size, val_size=val_size
    )

    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    val_dataset = torch.utils.data.Subset(dataset, val_idx)
    test_dataset = torch.utils.data.Subset(dataset, test_idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, dataset
