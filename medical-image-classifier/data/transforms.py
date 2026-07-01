"""
数据增强与预处理变换模块
通过配置字典自动构建训练/验证阶段的 torchvision transform 管道。
"""

from torchvision import transforms
from typing import Dict, Any, Optional, List, Tuple


def build_train_transform(config: dict) -> transforms.Compose:
    """根据配置构建训练集数据增强管道。"""
    aug_cfg = config.get("augmentation", {}).get("train", {})
    image_size = config.get("data", {}).get("image_size", 224)

    pipeline: List[Any] = []

    # 随机裁剪缩放
    if "random_resized_crop" in aug_cfg:
        params = aug_cfg["random_resized_crop"]
        pipeline.append(
            transforms.RandomResizedCrop(
                size=image_size,
                scale=tuple(params.get("scale", [0.8, 1.0])),
                ratio=tuple(params.get("ratio", [0.75, 1.333])),
            )
        )
    else:
        pipeline.append(transforms.Resize((image_size, image_size)))

    # 随机水平翻转
    flip_prob = aug_cfg.get("random_horizontal_flip", 0)
    if flip_prob > 0:
        pipeline.append(transforms.RandomHorizontalFlip(flip_prob))

    # 随机旋转
    rot_deg = aug_cfg.get("random_rotation", 0)
    if rot_deg > 0:
        pipeline.append(transforms.RandomRotation(rot_deg))

    # 色彩抖动
    if "color_jitter" in aug_cfg:
        cj = aug_cfg["color_jitter"]
        pipeline.append(
            transforms.ColorJitter(
                brightness=cj.get("brightness", 0.2),
                contrast=cj.get("contrast", 0.2),
                saturation=cj.get("saturation", 0.1),
                hue=cj.get("hue", 0.1),
            )
        )

    pipeline.append(transforms.ToTensor())

    # 归一化
    if "normalize" in aug_cfg:
        norm = aug_cfg["normalize"]
        pipeline.append(
            transforms.Normalize(
                mean=tuple(norm.get("mean", [0.485, 0.456, 0.406])),
                std=tuple(norm.get("std", [0.229, 0.224, 0.225])),
            )
        )

    return transforms.Compose(pipeline)


def build_val_transform(config: dict) -> transforms.Compose:
    """构建验证/测试集变换管道（不做随机增强）。"""
    aug_cfg = config.get("augmentation", {}).get("val", {})
    image_size = config.get("data", {}).get("image_size", 224)

    pipeline: List[Any] = []

    resize_size = aug_cfg.get("resize", image_size + 32)
    pipeline.append(transforms.Resize((resize_size, resize_size)))

    if "center_crop" in aug_cfg:
        crop_size = aug_cfg["center_crop"]
        pipeline.append(transforms.CenterCrop(crop_size))
    else:
        pipeline.append(transforms.CenterCrop(image_size))

    pipeline.append(transforms.ToTensor())

    if "normalize" in aug_cfg:
        norm = aug_cfg["normalize"]
        pipeline.append(
            transforms.Normalize(
                mean=tuple(norm.get("mean", [0.485, 0.456, 0.406])),
                std=tuple(norm.get("std", [0.229, 0.224, 0.225])),
            )
        )

    return transforms.Compose(pipeline)


def build_inference_transform(image_size: int = 224) -> transforms.Compose:
    """构建推理变换（保持验证集一致的预处理流程）。"""
    return transforms.Compose(
        [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
