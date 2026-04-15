"""
utils 包初始化
导出损失函数和评估指标的核心接口
"""

from .loss_functions import custom_loss
from .evaluation import evaluate_model, mean_relative_error
