"""
ResNet Transfer Learning — 基于预训练 ResNet 的迁移学习模型
支持 ResNet18/34/50 及 DenseNet121，并提供主干冻结功能。
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional


# 支持的模型注册表
SUPPORTED_MODELS = {
    "resnet18": models.resnet18,
    "resnet34": models.resnet34,
    "resnet50": models.resnet50,
    "resnet101": models.resnet101,
    "densenet121": models.densenet121,
}


def build_model(
    model_name: str = "resnet50",
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """构建迁移学习分类模型。

    Args:
        model_name:     模型架构名称（见 SUPPORTED_MODELS）
        num_classes:    分类数
        pretrained:     是否加载 ImageNet 预训练权重
        freeze_backbone: 是否冻结骨干网络（只训练分类头）

    Returns:
        配置好的 PyTorch 模型
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"不支持的模型: {model_name}。可选: {list(SUPPORTED_MODELS.keys())}"
        )

    # 加载预训练模型
    weights = "DEFAULT" if pretrained else None
    model = SUPPORTED_MODELS[model_name](weights=weights)

    # 获取分类头输入特征数
    if "densenet" in model_name:
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    else:
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    # 冻结骨干网络
    if freeze_backbone:
        for name, param in model.named_parameters():
            if "fc" not in name and "classifier" not in name:
                param.requires_grad = False

    return model


def count_trainable_params(model: nn.Module) -> int:
    """统计可训练参数数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model: nn.Module) -> str:
    """返回模型摘要信息。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = count_trainable_params(model)
    return (
        f"总参数量: {total:,}\n"
        f"可训练参数: {trainable:,}\n"
        f"冻结比例: {(1 - trainable / total) * 100:.1f}%"
    )


if __name__ == "__main__":
    print("=" * 50)
    print("ResNet50 (pretrained, fine-tune)")
    model = build_model("resnet50", num_classes=2, pretrained=True, freeze_backbone=False)
    print(get_model_info(model))

    dummy = torch.randn(4, 3, 224, 224)
    out = model(dummy)
    print(f"Output shape: {out.shape}")

    print("\n" + "=" * 50)
    print("ResNet50 (frozen backbone)")
    model_frozen = build_model("resnet50", num_classes=2, pretrained=True, freeze_backbone=True)
    print(get_model_info(model_frozen))
