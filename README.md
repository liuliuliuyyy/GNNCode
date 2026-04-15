# PCIe 连接器 S 参数预测 — GNN 代码说明文档

## 一、项目概述

本项目使用 **图神经网络 (GNN)** 预测 PCIe 高速连接器的 S 参数（散射参数）频域响应。

**核心思路**：将连接器的三维几何结构表示为图（Graph），节点对应几何特征，边表示拓扑连接关系。GNN 通过消息传递机制学习几何结构到电磁仿真结果（S 参数）的映射。

**输入**：预处理好的图数据（`graph_data.pt`，含节点特征、边索引、边属性）  
**输出**：4 个 S 参数在指定频段内各频率点的 dB 值（S11、S21、S22、S12）

---

## 二、项目结构

```
GNNCode/
├── config.py               # 全局配置文件（路径、超参数、训练参数）
├── data_loader.py          # 数据加载模块（Dataset、DataLoader、数据划分）
├── model_definition.py     # GNN 模型定义（调用 PyG 官方模型）
├── train.py                # 训练主程序（训练循环、验证、早停、日志）
├── inference.py            # 推理与可视化程序
├── utils/
│   ├── __init__.py         # 包导出（custom_loss, evaluate_model）
│   ├── loss_functions.py   # 自定义复合损失函数
│   └── evaluation.py       # 评估指标（MRE、MAE、RMSE、谐振 MAE）
├── _inspect.py             # 调试脚本：查看单个 graph_data.pt 的内部结构
├── _check_dims.py          # 调试脚本：统计所有样本的节点/边特征维度分布
└── checkpoints/            # 模型权重和训练日志（训练时自动创建）
    ├── best_model.pt       # 最优模型权重
    ├── train_log1.txt      # 训练日志（自动递增编号）
    ├── train_log2.txt
    └── ...
```

---

## 三、数据集说明（product_family_data）

### 3.1 整体结构

```
product_family_data/
├── index.csv                                    # 索引文件（219 条记录）
├── PCIe_AICBeamOM_Enyu0620_US_20250620/         # 样本文件夹（每个对应一种连接器设计）
│   ├── graph_data.pt                            # 预处理好的 PyG 图数据
│   ├── PCIe_..._HFSSDesign1.s4p                 # HFSS 仿真导出的 S 参数（Touchstone 格式）
│   ├── PCIe_..._nodes.csv                       # 节点表（几何特征）
│   ├── PCIe_..._rels.csv                        # 边表（拓扑连接关系）
│   ├── PCIe_....aedt                            # HFSS 工程文件
│   └── PCIe_....step                            # 3D STEP 几何模型
├── PCIe_Baseline_FullBlown_SGGS_US_20250531/
├── ...（共 219 个样本文件夹）
```

### 3.2 index.csv

索引文件，共 219 行，3 列：

| 列名 | 说明 | 示例 |
|------|------|------|
| `nodes_csv` | 节点 CSV 路径（带 `data/` 前缀） | `data/PCIe_XXX/PCIe_XXX_nodes.csv` |
| `rels_csv` | 边 CSV 路径（带 `data/` 前缀） | `data/PCIe_XXX/PCIe_XXX_rels.csv` |
| `s4p_path` | S 参数文件路径（带 `s4p/` 前缀） | `s4p/PCIe_XXX_HFSSDesign1.s4p` |

> **注意**：CSV 中的 `data/` 和 `s4p/` 前缀是虚拟的，实际文件系统中不存在这两个子目录。`data_loader.py` 已处理此映射。

### 3.3 单个样本文件夹

每个文件夹代表一种 PCIe 连接器设计变体：

| 文件 | 格式 | 说明 |
|------|------|------|
| `graph_data.pt` | PyTorch 序列化字典 | 预处理好的图数据，格式为 `{"data": Data(x, edge_index, edge_attr), "artifact": {...}}`。节点特征维度 39-47 不等 |
| `*_HFSSDesign1.s4p` | Touchstone (.s4p) | HFSS 电磁仿真的 4 端口 S 参数结果，含 S11/S21/S22/S12 在全频段的 dB 值 |
| `*_nodes.csv` | CSV | 节点表，描述连接器各部件的几何属性 |
| `*_rels.csv` | CSV | 边表，描述部件之间的拓扑连接关系 |
| `*.aedt` | HFSS 工程 | Ansys HFSS 仿真工程文件（本代码不直接使用） |
| `*.step` | STEP 3D 模型 | 连接器三维几何模型（本代码不直接使用） |

### 3.4 文件夹命名规则

格式：`PCIe_<系列>_<变体>_<仿真类型>_<日期>`

- **系列**：`Baseline07c1`、`AICBeamOM` 等，表示基础设计版本
- **变体**：`A01`、`B02`、`H03` 等，表示参数变化
- **仿真类型**：`US`（Unit-Strip）、`SGGS`、`Q2D` 等
- **日期**：`20250620` 格式，用于时间序列划分

### 3.5 数据统计

- 总样本数：219（index.csv 记录数）
- 有效样本数：217（2 个缺少 .s4p 文件）
- 节点特征维度：39-47（统一零填充到 47）
- 边属性维度：2
- 每个图的节点数：约 25000
- 日期范围：2025-05-30 至 2025-07-03

---

## 四、各模块详细说明

### 4.1 `config.py` — 全局配置文件

集中管理所有可配置项，修改参数只需改这一个文件。

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| **路径配置** | | |
| `PROJECT_ROOT` | 自动检测 | GNNCode 所在目录 |
| `DATA_ROOT` | `../product_family_data` | 数据根目录，含 `index.csv` 和所有样本文件夹 |
| `SAVE_DIR` | `./checkpoints` | 模型权重和日志保存目录 |
| **模型超参数** | | |
| `MAX_NODE_FEAT_DIM` | 47 | 所有样本中节点特征的最大维度（不足的零填充） |
| `HIDDEN_DIM` | 128 | GNN 隐藏层维度 |
| `NUM_LAYERS` | 3 | 图卷积层数 |
| `DROPOUT` | 0.3 | Dropout 比率 |
| `GNN_TYPE` | `"GCN"` | GNN 变体，可选 `"GCN"` / `"GAT"` / `"GraphSAGE"` / `"GIN"` |
| **训练参数** | | |
| `BATCH_SIZE` | 4 | 每 batch 的图个数 |
| `EPOCHS` | 200 | 最大训练轮数 |
| `LEARNING_RATE` | 1e-3 | 初始学习率 |
| `WEIGHT_DECAY` | 1e-5 | L2 正则化系数 |
| `EARLY_STOP_PATIENCE` | 30 | 早停耐心值（连续 N 个 epoch 验证 loss 未改善则停止） |
| **频段设置** | | |
| `FREQ_RANGE` | `[36, 48]` | 训练使用的频段范围（GHz） |
| **损失函数权重** | | |
| `LAMBDA_SMOOTH` | 0.1 | 平滑损失权重 |
| `LAMBDA_OSC` | 0.1 | 振荡损失权重 |
| `LAMBDA_RESONANCE` | 0.5 | 谐振损失权重 |
| `SMOOTH_THRESHOLD` | 2.0 | 平滑区域判定的二阶导数阈值 |
| **数据划分** | | |
| `TRAIN_SIZE` | 140 | 训练集样本数 |
| `VAL_SIZE` | 30 | 验证集样本数 |
| `TEST_SIZE` | 31 | 测试集样本数（剩余全部） |
| **其他** | | |
| `DEVICE` | 自动检测 | `cuda` 或 `cpu` |
| `RANDOM_SEED` | 42 | 随机种子，保证实验可复现 |

---

### 4.2 `data_loader.py` — 数据加载模块

#### 4.2.1 路径解析

数据结构：`index.csv` 中的路径带有 `data/` 和 `s4p/` 前缀，但实际文件系统中没有这两个子目录。

- `_resolve_sample_dir(root_dir, nodes_csv_field)`：从 `index.csv` 的 `nodes_csv` 列提取样本文件夹名，去掉 `data/` 前缀。
  - 例：`data/PCIe_XXX/PCIe_XXX_nodes.csv` → `<root>/PCIe_XXX/`
- `_resolve_s4p_path(sample_dir, s4p_field)`：从 `s4p_path` 列提取文件名，定位到样本文件夹内。
  - 例：`s4p/PCIe_XXX_HFSSDesign1.s4p` → `<sample_dir>/PCIe_XXX_HFSSDesign1.s4p`

#### 4.2.2 S 参数标签提取

`load_s4p_labels(s4p_path, freq_range=None)`：

1. 使用 `scikit-rf`（skrf）库读取 `.s4p` Touchstone 文件
2. 提取 4 个 S 参数的 dB 值：S11（回波损耗端口1）、S21（插入损耗）、S22（回波损耗端口2）、S12（反向插入损耗）
3. 按 `freq_range` 筛选频段（默认 36-48 GHz）
4. 返回 `[freq_points, 4]` 的 Tensor 和对应频率数组

#### 4.2.3 `ConnectorDataset`（PyG Dataset 子类）

初始化时：
1. 读取 `index.csv`
2. 验证每个样本的 `graph_data.pt` 和 `.s4p` 文件是否都存在
3. 过滤掉无效样本（当前 219 中有 2 个缺少 `.s4p`，实际有效 217 个）

`get(idx)` 方法（按需加载单个样本）：
1. 从 `graph_data.pt` 加载图数据（存储格式为字典 `{"data": Data, "artifact": dict}`）
2. 节点特征零填充：不同样本的节点特征维度不同（39-47），统一填充到 `MAX_NODE_FEAT_DIM=47`
3. 从 `.s4p` 文件提取 S 参数标签，展平为一维向量 `[freq_points × 4]` 赋值给 `data.y`

#### 4.2.4 数据划分

`split_dataset_by_time()`：
- 按样本文件夹名称中的日期字段（如 `20250620`）升序排序
- 前 140 个作为训练集、接下来 30 个作为验证集、剩余作为测试集
- 这种时间序列划分模拟实际场景：用历史数据训练，预测未来设计

#### 4.2.5 `create_dataloaders()`

一步完成：创建 Dataset → 调用划分函数 → 返回 `train_loader`、`val_loader`、`test_loader` 及原始 `dataset`。

---

### 4.3 `model_definition.py` — GNN 模型定义

#### 模型架构

```
输入: PyG Data (x, edge_index, batch)
  │
  ▼
PyG 官方 GNN Backbone (GCN / GAT / GraphSAGE / GIN)
  ├─ num_layers 层图卷积
  ├─ 每层后: BatchNorm + ReLU/ELU + Dropout
  ├─ 残差连接（官方实现内置）
  └─ Jumping Knowledge (jk="cat"): 拼接所有层输出 → 投影到 hidden_dim
  │
  ▼
全局池化: global_mean_pool ⊕ global_max_pool → [batch_size, hidden_dim × 2]
  │
  ▼
MLP 回归头:
  Linear(hidden_dim×2, hidden_dim) → ReLU → Dropout
  Linear(hidden_dim, hidden_dim//2) → ReLU
  Linear(hidden_dim//2, output_dim)
  │
  ▼
输出: [batch_size, freq_points × 4]
```

**关键设计**：

- **GNN Backbone**：直接调用 `torch_geometric.nn.models` 下的官方高级 API（`GCN`、`GAT`、`GraphSAGE`、`GIN`），通过 `config.py` 中的 `GNN_TYPE` 切换。
- **Jumping Knowledge (`jk="cat"`)**：拼接所有中间层的节点表示再投影，让模型同时利用浅层局部信息和深层全局信息。
- **双池化拼接**：Mean Pool 捕捉全局平均特征，Max Pool 捕捉显著特征，拼接后信息更丰富。
- **MLP 回归头**：3 层全连接网络，逐步降维到输出维度 `freq_points × 4`。

#### 支持的 GNN 变体

| 类型 | PyG 类 | 特点 |
|------|--------|------|
| `"GCN"` | `torch_geometric.nn.models.GCN` | 图卷积网络，最经典，对称归一化聚合 |
| `"GAT"` | `torch_geometric.nn.models.GAT` | 图注意力网络，注意力加权聚合，效果通常更好但更慢 |
| `"GraphSAGE"` | `torch_geometric.nn.models.GraphSAGE` | 采样聚合，适合大图 |
| `"GIN"` | `torch_geometric.nn.models.GIN` | 图同构网络，理论表达力最强（等价于 WL-test） |

---

### 4.4 `utils/loss_functions.py` — 自定义复合损失函数

总损失公式：

$$L = L_{\text{mae}} + \lambda_1 \cdot L_{\text{smooth}} + \lambda_2 \cdot L_{\text{osc}} + \lambda_3 \cdot L_{\text{resonance}}$$

#### 4.4.1 MAE 损失（$L_{\text{mae}}$）

$$L_{\text{mae}} = \frac{1}{N} \sum_{i} |y_{\text{pred},i} - y_{\text{true},i}|$$

基础回归损失项。

#### 4.4.2 平滑损失（$L_{\text{smooth}}$）

$$L_{\text{smooth}} = \text{mean}\left( M_{\text{smooth}} \cdot \left(\frac{d^2 y}{dx^2}\right)^2 \right)$$

其中：
- 二阶导数使用中心差分近似：$\frac{d^2 y}{dx^2}[i] \approx y[i+1] - 2y[i] + y[i-1]$
- 掩码 $M_{\text{smooth}}[i] = 1$ 若 $\left|\frac{d^2 y}{dx^2}[i]\right| \leq \tau_{\text{smooth}}$，否则为 0
- 仅惩罚平滑区域的曲率，不影响谐振区域的自然弯曲

#### 4.4.3 振荡损失（$L_{\text{osc}}$）

$$L_{\text{osc}} = \frac{1}{N-2} \sum_{i=1}^{N-2} \mathbb{1}\left[ \Delta y[i] \cdot \Delta y[i-1] < 0 \right]$$

计算相邻一阶差分的符号变化比例。符号变化越多 → 高频振荡越剧烈 → 惩罚越大。

#### 4.4.4 谐振损失（$L_{\text{resonance}}$）

$$L_{\text{resonance}} = \text{mean}\left( W \cdot |y_{\text{pred}} - y_{\text{true}}| \right)$$

步骤：
1. 检测真实 S 参数曲线中的局部极小值点（谐振频率）
2. 在极小值点 ±5 个频率点范围内，将权重设为 5.0（其余为 1.0）
3. 计算加权 MAE

**目的**：让模型更精确地拟合谐振频率和谐振深度，这是 SI 分析中最关键的特征。

#### 4.4.5 `custom_loss()` 总入口

- 接收展平的预测和目标 `[batch, output_dim]`
- 内部重塑为 `[batch, freq_points, 4]` 后分别计算各子损失
- 返回 `(total_loss, loss_dict)`，`loss_dict` 用于训练日志记录

---

### 4.5 `utils/evaluation.py` — 评估指标

`evaluate_model(model, dataloader, device)` 返回以下指标：

| 指标 | 公式 | 说明 |
|------|------|------|
| `mean_relative_error` (MRE) | $\frac{1}{N}\sum \frac{\|pred - true\|}{\|true\| + 5.0}$ | 平均相对误差，ε=5.0 防止分母为零 |
| `MAE` | $\frac{1}{N}\sum \|pred - true\|$ | 平均绝对误差 |
| `RMSE` | $\sqrt{\frac{1}{N}\sum (pred - true)^2}$ | 均方根误差 |
| `resonance_MAE` | 谐振区域（局部极小值点 ±5 点范围）的 MAE | 谐振拟合精度 |

---

### 4.6 `train.py` — 训练主程序

#### 完整训练流程（6 步）

```
[1/6] 加载数据集 → 验证有效样本 → 按时间划分 → 创建 DataLoader
[2/6] 从首个样本推断维度（节点特征维度、频率点数、输出维度）
[3/6] 初始化 GNN 模型，打印参数量
[4/6] 训练循环（逐 epoch）
[5/6] 加载最优模型，在测试集上评估
[6/6] 输出测试集各项指标
```

#### 训练细节

- **优化器**：AdamW（解耦权重衰减）
- **学习率调度**：Cosine 退火 + 5 epoch 线性 Warmup
  - 前 5 个 epoch：学习率从 $\frac{1}{5}\text{lr}$ 线性增长到 $\text{lr}$
  - 之后：按余弦曲线从 $\text{lr}$ 衰减到接近 0
- **梯度裁剪**：`max_norm=5.0`，防止梯度爆炸
- **早停**：连续 30 个 epoch 验证 loss 未创新低则停止训练
- **模型保存**：每当验证 loss 创新低时保存权重到 `checkpoints/best_model.pt`
  - 使用 `BytesIO` 中转保存，绕过 PyTorch C++ 层不支持中文路径的问题
- **可复现性**：固定 Python / NumPy / PyTorch 随机种子

#### 进度显示

- batch 级别：ASCII 进度条（`[########------------] 10/35 28% loss=6.69`），单行覆盖显示
- epoch 级别：详细日志行，含训练 loss（及 4 个子损失分量）、验证 loss、学习率、耗时
- 日志同时输出到终端和文件，文件自动递增命名：`train_log1.txt`、`train_log2.txt`...

---

### 4.7 `inference.py` — 推理与可视化程序

#### 功能

1. **单样本推理**：`predict_s_parameters(model, graph_data_path)`
   - 加载 `graph_data.pt` → 模型前向传播 → 返回 `[freq_points, 4]` 的预测 S 参数

2. **可视化对比**：`visualize_prediction(pred, target, freqs)`
   - 绘制 2×2 子图（S11、S21、S22、S12）
   - 蓝线=真实值，红虚线=预测值
   - 每张子图标注 MAE

3. **加载模型**：`load_trained_model(model_path, node_feat_dim, output_dim)`
   - 使用文件对象加载，兼容中文路径

#### 命令行使用

```bash
python inference.py --sample_dir <样本文件夹路径> [--model <模型路径>] [--save_fig <图片保存路径>]
```

示例：
```bash
python inference.py \
  --sample_dir "E:\竞赛相关\product_family_data\product_family_data\PCIe_Baseline04_US_20250605" \
  --save_fig prediction.png
```

---

### 4.8 `_inspect.py` — 调试脚本：查看图数据结构

用于查看单个 `graph_data.pt` 文件的内部结构。

**功能**：
- 加载指定的 `graph_data.pt`
- 判断存储格式（dict 还是原始 Data 对象）
- 打印每个字段的类型、shape、dtype

**输出示例**：
```
类型: <class 'dict'>
  data: Data, value=Data(x=[24576, 43], edge_index=[2, 98304], edge_attr=[98304, 2])
  artifact: dict, value={'name': 'PCIe_XXX', ...}
```

**用途**：开发过程中用于确认 `graph_data.pt` 的存储格式是字典而非原始 PyG Data 对象，从而修复了数据加载的 `AttributeError: 'dict' object has no attribute 'y'` 报错。

---

### 4.9 `_check_dims.py` — 调试脚本：统计特征维度分布

遍历所有样本，统计节点特征（`x`）和边属性（`edge_attr`）的维度分布。

**功能**：
- 读取所有 `graph_data.pt`
- 统计 `(x_dim, edge_attr_dim)` 的出现次数
- 打印每种维度组合的样本数和示例文件夹

**输出示例**：
```
(x_dim, edge_attr_dim) -> count:
  (39, 2): 3 samples, e.g. PCIe_Baseline_FullBlown_SGGS_US_20250531
  (43, 2): 150 samples, e.g. PCIe_AICBeamOM_Enyu0620_US_20250620
  (47, 2): 66 samples, e.g. PCIe_Baseline07c1_Try01_US_20250629
```

**用途**：确定了节点特征维度范围为 39-47，从而设置 `MAX_NODE_FEAT_DIM=47` 并实现零填充策略，修复了训练时的 `RuntimeError: tensor size mismatch` 报错。

---

## 五、数据流转关系

```
index.csv（219 条）
  │  路径解析 + 有效性过滤
  ▼
ConnectorDataset（217 有效样本）
  │  每个样本:
  │    graph_data.pt → Data(x, edge_index, edge_attr)  ← 图结构输入
  │    .s4p 文件     → y [freq_points × 4]             ← 标签
  │    x 零填充到 47 维
  │
  ├── 按日期排序 ──→ 训练集 (140) / 验证集 (30) / 测试集 (47)
  │
  ▼
DataLoader（按 batch_size=4 分批）
  │
  ▼
ConnectorGNN 模型
  │  GNN backbone (消息传递 × num_layers)
  │  → 全局池化 (mean + max)
  │  → MLP 回归头
  │
  ▼
预测输出 [batch_size, freq_points × 4]
  │  与 target 计算复合损失
  ▼
反向传播 → 更新权重
```

---

## 六、依赖环境

| 库 | 用途 |
|----|------|
| `torch` | 深度学习框架 |
| `torch_geometric` (PyG) | 图神经网络框架 |
| `scikit-rf` (skrf) | 读取 .s4p Touchstone 文件 |
| `pandas` | 读取 index.csv |
| `numpy` | 数值计算 |
| `matplotlib` | 推理结果可视化 |

---

## 七、快速使用

### 训练

```bash
cd GNNCode
python train.py
```

训练结束后，最优模型保存在 `checkpoints/best_model.pt`，日志保存在 `checkpoints/train_logN.txt`。

### 推理

```bash
python inference.py --sample_dir <样本路径>
```

### 切换 GNN 类型

编辑 `config.py` 中的 `GNN_TYPE`：

```python
GNN_TYPE = "GAT"        # 或 "GCN", "GraphSAGE", "GIN"
```

### 调整频段

```python
FREQ_RANGE = [36, 48]   # 修改为需要的频段范围 (GHz)
```
