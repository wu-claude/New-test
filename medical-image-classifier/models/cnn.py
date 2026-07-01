"""
Custom CNN — 自定义卷积神经网络
适用于医学影像二分类/多分类任务。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class ConvBlock(nn.Module):
    """卷积块: Conv2d + BatchNorm + ReLU + (可选 Pool)"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        use_pool: bool = True,
        pool_kernel: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if use_pool:
            layers.append(nn.MaxPool2d(pool_kernel))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN(nn.Module):
    """可配置的医学影像分类 CNN。

    默认结构:
        Conv(3→64) → Pool → Conv(64→128) → Pool → Conv(128→256) → Pool
        → Conv(256→512) → Pool → AdaptiveAvgPool → FC(512→256) → FC(256→num_classes)

    Args:
        num_classes:   分类数
        in_channels:   输入通道数 (默认 RGB=3)
        base_channels: 初始通道基数
        dropout:       Dropout 比率
    """

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 3,
        base_channels: int = 64,
        dropout: float = 0.5,
    ):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(in_channels, base_channels, dropout=0.0),
            ConvBlock(base_channels, base_channels * 2, dropout=0.0),
            ConvBlock(base_channels * 2, base_channels * 4, dropout=0.1),
            ConvBlock(base_channels * 4, base_channels * 8, dropout=0.1),
        )

        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(base_channels * 8, base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.8),
            nn.Linear(base_channels * 4, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def get_feature_vector(self, x: torch.Tensor) -> torch.Tensor:
        """提取特征向量（用于可视化 / t-SNE）。"""
        x = self.features(x)
        x = self.global_pool(x)
        return torch.flatten(x, 1)


if __name__ == "__main__":
    model = CustomCNN(num_classes=2)
    dummy = torch.randn(4, 3, 224, 224)
    out = model(dummy)
    print(f"CustomCNN output shape: {out.shape}")  # [4, 2]
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
