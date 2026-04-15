import torch
import warnings
warnings.filterwarnings("ignore")

path = r"E:\竞赛相关\product_family_data\product_family_data\PCIe_AICBeamOM_Enyu0620_US_20250620\graph_data.pt"
data = torch.load(path, weights_only=False)
print("类型:", type(data))

if isinstance(data, dict):
    for k, v in data.items():
        if hasattr(v, 'shape'):
            print(f"  {k}: {type(v).__name__}, shape={v.shape}, dtype={v.dtype}")
        else:
            print(f"  {k}: {type(v).__name__}, value={repr(v)[:200]}")
else:
    print(data)
    if hasattr(data, '__dict__'):
        for k, v in data.__dict__.items():
            if hasattr(v, 'shape'):
                print(f"  {k}: {type(v).__name__}, shape={v.shape}")
            else:
                print(f"  {k}: {type(v).__name__}")
