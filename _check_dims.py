"""检查所有样本的 edge_attr 维度分布"""
import warnings
warnings.filterwarnings("ignore")
import torch
import pandas as pd
from pathlib import Path
from collections import Counter

root = Path(r"E:\竞赛相关\product_family_data\product_family_data")
df = pd.read_csv(root / "index.csv")

dims = Counter()
examples = {}

for i, row in df.iterrows():
    rel = Path(row["nodes_csv"])
    folder = rel.parts[1]
    gp = root / folder / "graph_data.pt"
    if not gp.exists():
        continue
    loaded = torch.load(gp, weights_only=False)
    data = loaded["data"] if isinstance(loaded, dict) and "data" in loaded else loaded
    
    x_dim = data.x.shape[1]
    ea_dim = data.edge_attr.shape[1] if data.edge_attr is not None else 0
    key = (x_dim, ea_dim)
    dims[key] += 1
    if key not in examples:
        examples[key] = folder

print("(x_dim, edge_attr_dim) -> count:")
for k, v in sorted(dims.items()):
    print(f"  {k}: {v} samples, e.g. {examples[k]}")
