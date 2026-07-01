"""
Medical Image Dataset — 医学影像数据集加载模块
支持从文件夹结构自动加载，兼容 ImageFolder 格式。

目录结构约定:
    data/medical_images/
        train/
            正常/
            病变/
        val/
            正常/
            病变/
        test/
            正常/
            病变/
"""

import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets


class MedicalImageDataset(Dataset):
    """医学影像数据集，支持文件夹格式加载与元信息记录。"""

    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        is_train: bool = True,
        class_names: Optional[List[str]] = None,
    ):
        """
        Args:
            root_dir:  数据集根目录（包含类别子文件夹）
            transform: torchvision 变换管道
            is_train:  是否为训练集（影响默认 transform）
            class_names: 类别名称列表（自动推断时可为 None）
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.is_train = is_train

        if not self.root_dir.exists():
            raise FileNotFoundError(f"数据集目录不存在: {self.root_dir}")

        # 使用 ImageFolder 加载
        self.dataset = datasets.ImageFolder(str(self.root_dir), transform=None)

        # 类别映射
        self.classes = class_names or [self.dataset.classes[i] for i in range(len(self.dataset.classes))]
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.idx_to_class = {i: cls for cls, i in self.class_to_idx.items()}

        print(f"📦 加载数据集: {self.root_dir}")
        print(f"   类别数: {len(self.classes)} → {self.classes}")
        print(f"   样本数: {len(self.dataset)}")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, str]:
        path, label = self.dataset.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, str(Path(path).name)

    def get_class_distribution(self) -> Dict[str, int]:
        """返回每个类别的样本数量统计。"""
        counts: Dict[str, int] = {cls: 0 for cls in self.classes}
        for _, label in self.dataset.samples:
            counts[self.idx_to_class[label]] += 1
        return counts


def create_dataloaders(
    config: dict,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """创建训练 / 验证 / 测试 DataLoader。

    Args:
        config:        配置字典
        train_transform: 训练集变换（默认使用 transforms 模块中的设置）
        val_transform:   验证/测试集变换

    Returns:
        (train_loader, val_loader, test_loader)
    """
    data_cfg = config["data"]
    train_dir = data_cfg.get("train_dir")
    val_dir = data_cfg.get("val_dir")
    test_dir = data_cfg.get("test_dir")

    batch_size = data_cfg.get("batch_size", 32)
    num_workers = data_cfg.get("num_workers", 4)
    class_names = data_cfg.get("class_names")

    loaders: List[Optional[DataLoader]] = []

    for dir_key, is_train in [
        (train_dir, True),
        (val_dir, False),
        (test_dir, False),
    ]:
        if not dir_key or not Path(dir_key).exists():
            loaders.append(None)
            continue

        transform = train_transform if is_train else val_transform
        dataset = MedicalImageDataset(
            root_dir=dir_key,
            transform=transform,
            is_train=is_train,
            class_names=class_names,
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
        loaders.append(loader)

    return tuple(loaders)


def split_dataset(
    source_dir: str,
    output_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    """将原始数据集按比例划分为 train / val / test。

    Args:
        source_dir: 原始数据目录，子文件夹为类别名
        output_dir: 输出根目录
        train_ratio: 训练集比例
        val_ratio:   验证集比例
        seed:        随机种子
    """
    random.seed(seed)
    source = Path(source_dir)
    output = Path(output_dir)

    classes = [d for d in source.iterdir() if d.is_dir()]

    for cls_dir in classes:
        cls_name = cls_dir.name
        images = list(cls_dir.glob("*"))
        random.shuffle(images)

        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        splits = {
            "train": images[:n_train],
            "val": images[n_train : n_train + n_val],
            "test": images[n_train + n_val:],
        }

        for split_name, split_images in splits.items():
            target_dir = output / split_name / cls_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for img in split_images:
                img_link = target_dir / img.name
                if not img_link.exists():
                    os.symlink(str(img.resolve()), str(img_link))

        print(f"📁 {cls_name}: train={n_train}, val={n_val}, test={n_total - n_train - n_val}")

    print(f"✅ 数据集划分完成 → {output}")
