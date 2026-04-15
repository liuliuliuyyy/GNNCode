"""
model_definition.py — GNN 模型定义
直接调用 PyTorch Geometric 官方高级模型 API（GCN / GAT / GraphSAGE / GIN）。

网络结构：
  PyG 官方 GNN backbone → 全局池化（Mean + Max 拼接） → MLP 回归头 → S 参数预测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.models import GCN, GAT, GraphSAGE, GIN
from torch_geometric.nn import global_mean_pool, global_max_pool


# 官方模型名称映射
_GNN_REGISTRY = {
    "GCN": GCN,
    "GAT": GAT,
    "GraphSAGE": GraphSAGE,
    "GIN": GIN,
}


class ConnectorGNN(nn.Module):
    """
    连接器 SI 性能预测图神经网络。
    GNN backbone 使用 PyG 官方实现（内置 BatchNorm、残差连接、Dropout 等）。

    Args:
        node_feat_dim: 输入节点特征维度
        hidden_dim:    隐藏层维度
        output_dim:    输出维度 = freq_points × 4
        num_layers:    图卷积总层数
        dropout:       Dropout 比率
        gnn_type:      "GCN" / "GAT" / "GraphSAGE" / "GIN"
    """

    def __init__(self, node_feat_dim, hidden_dim, output_dim,
                 num_layers=3, dropout=0.3, gnn_type="GCN"):
        super().__init__()

        if gnn_type not in _GNN_REGISTRY:
            raise ValueError(
                f"不支持的 GNN 类型: {gnn_type}，"
                f"可选: {', '.join(_GNN_REGISTRY.keys())}"
            )

        # ---- PyG 官方 GNN backbone ----
        gnn_cls = _GNN_REGISTRY[gnn_type]
        self.backbone = gnn_cls(
            in_channels=node_feat_dim,
            hidden_channels=hidden_dim,
            num_layers=num_layers,
            out_channels=hidden_dim,
            dropout=dropout,
            norm="batch_norm",     # 每层后加 BatchNorm
            jk="cat",             # Jumping Knowledge: 拼接所有层输出
        )

        # 指定了 out_channels 后，PyG 内部会将 JK 拼接结果投影到 out_channels
        backbone_out_dim = hidden_dim

        self.dropout = dropout

        # ---- MLP 回归头 ----
        # 全局池化 Mean + Max 拼接，所以输入维度 × 2
        mlp_input_dim = backbone_out_dim * 2
        self.fc1 = nn.Linear(mlp_input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, output_dim)

    def forward(self, data):
        """
        前向传播。

        Args:
            data: PyG Batch 对象，需含 x, edge_index, batch

        Returns:
            out: Tensor, shape [batch_size, output_dim]
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # ---- PyG 官方 GNN forward ----
        x = self.backbone(x, edge_index)

        # ---- 全局池化：Mean + Max 拼接 ----
        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)
        x = torch.cat([x_mean, x_max], dim=1)

        # ---- MLP 回归头 ----
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x
