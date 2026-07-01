"""
Train — 训练主入口
支持完整训练流程：数据加载 → 模型构建 → 训练循环 → 验证 → 可视化 → 模型保存。
支持早停、学习率调度、TensorBoard 日志、断点续训。

用法:
    python train.py                          # 使用默认 config.yaml
    python train.py --config config/custom.yaml
    python train.py --resume checkpoints/best.pth
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# 添加项目根目录到 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import MedicalImageDataset, create_dataloaders
from data.transforms import build_train_transform, build_val_transform
from models.cnn import CustomCNN
from models.resnet import build_model, get_model_info
from utils.metrics import MetricsTracker
from utils.logger import setup_logger, History
from utils.visualization import (
    plot_training_curves,
    plot_confusion_matrix,
    plot_roc_curve,
)

import yaml


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件。"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def get_device(device_setting: str = "auto") -> torch.device:
    """自动/手动选择设备。"""
    if device_setting == "auto":
        if torch.cuda.is_available():
            print(f"🚀 使用 GPU: {torch.cuda.get_device_name(0)}")
            return torch.device("cuda")
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            print("🚀 使用 Apple MPS")
            return torch.device("mps")
        else:
            print("💻 使用 CPU")
            return torch.device("cpu")
    return torch.device(device_setting)


def create_model(config: dict, num_classes: int) -> nn.Module:
    """根据配置创建模型。"""
    model_cfg = config["model"]
    model_name = model_cfg.get("name", "resnet50")

    if model_name == "custom_cnn":
        model = CustomCNN(
            num_classes=num_classes,
            in_channels=3,
            base_channels=model_cfg.get("base_channels", 64),
            dropout=model_cfg.get("dropout", 0.5),
        )
    else:
        model = build_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=model_cfg.get("pretrained", True),
            freeze_backbone=model_cfg.get("freeze_backbone", False),
        )

    return model


def build_optimizer(model: nn.Module, config: dict) -> optim.Optimizer:
    """构建优化器。"""
    lr = config["training"].get("lr", 0.001)
    momentum = config["training"].get("momentum", 0.9)
    weight_decay = config["training"].get("weight_decay", 0.0001)
    return optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)


def build_scheduler(optimizer: optim.Optimizer, config: dict, steps_per_epoch: int = 0):
    """构建学习率调度器。"""
    sch_cfg = config["training"]
    scheduler_type = sch_cfg.get("lr_scheduler", "cosine").lower()

    if scheduler_type == "step":
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=sch_cfg.get("lr_step_size", 10),
            gamma=sch_cfg.get("lr_gamma", 0.1),
        )
    elif scheduler_type == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=sch_cfg.get("epochs", 50)
        )
    elif scheduler_type == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=sch_cfg.get("lr_step_size", 10) // 2,
            factor=sch_cfg.get("lr_gamma", 0.1),
        )
    else:
        return None


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
) -> dict:
    """训练一个 epoch。"""
    model.train()
    tracker = MetricsTracker(
        num_classes=model.fc.out_features
        if hasattr(model, "fc")
        else model.classifier.out_features
        if hasattr(model, "classifier")
        else 2,
    )

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}", leave=False)
    for images, labels, _ in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        tracker.update(outputs, labels, loss.item())
        pbar.set_postfix(loss=loss.item())

    metrics = tracker.compute()
    return metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
) -> dict:
    """验证一个 epoch。"""
    model.eval()
    tracker = MetricsTracker(
        num_classes=model.fc.out_features
        if hasattr(model, "fc")
        else model.classifier.out_features
        if hasattr(model, "classifier")
        else 2,
    )

    pbar = tqdm(dataloader, desc=f"Val   Epoch {epoch}", leave=False)
    for images, labels, _ in pbar:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        tracker.update(outputs, labels, loss.item())
        pbar.set_postfix(loss=loss.item())

    metrics = tracker.compute()
    return metrics, tracker


def main():
    parser = argparse.ArgumentParser(description="Medical Image Classifier Training")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="配置文件路径")
    parser.add_argument("--resume", type=str, default=None, help="断点续训 checkpoint 路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 设置设备和日志
    device = get_device(config["training"].get("device", "auto"))
    log_dir = Path(config["training"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("train", log_dir=str(log_dir))
    writer = SummaryWriter(log_dir=str(log_dir / "tensorboard"))

    logger.info("=" * 60)
    logger.info("Medical Image Classifier — Training Start")
    logger.info("=" * 60)
    logger.info(f"配置文件: {args.config}")
    logger.info(f"设备: {device}")

    # 构建数据变换
    train_transform = build_train_transform(config)
    val_transform = build_val_transform(config)

    # 创建 DataLoader
    train_loader, val_loader, test_loader = create_dataloaders(
        config, train_transform, val_transform
    )
    if train_loader is None:
        logger.error("训练集未找到，请检查 data.train_dir 配置")
        sys.exit(1)

    # 获取类别数
    dataset: MedicalImageDataset = train_loader.dataset
    num_classes = len(dataset.classes)
    class_names = dataset.classes

    # 创建模型
    model = create_model(config, num_classes)
    model = model.to(device)
    logger.info(f"\n{get_model_info(model)}")

    # 损失函数与优化器
    weights = None
    if config["training"].get("use_class_weights", False):
        dist = dataset.get_class_distribution()
        total = sum(dist.values())
        weights = torch.tensor(
            [total / (len(dist) * count) for count in dist.values()],
            dtype=torch.float32,
        ).to(device)
        logger.info(f"类别权重: {weights}")

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)

    # 断点续训
    start_epoch = 1
    best_val_acc = 0.0
    history = History()
    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        logger.info(f"🔄 加载断点: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_val_acc = checkpoint.get("best_val_acc", 0.0)
        logger.info(f"从 epoch {start_epoch} 开始续训")

    # Early Stopping
    patience = config["training"].get("early_stop_patience", 10)
    no_improve_count = 0

    # ========== 训练循环 ==========
    epochs = config["training"].get("epochs", 50)
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()

        # 训练
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, logger)

        # 验证
        val_metrics, val_tracker = validate(model, val_loader, criterion, device, epoch, logger)

        epoch_time = time.time() - epoch_start

        # 日志记录
        logger.info(
            f"Epoch {epoch:3d}/{epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} | "
            f"Val  Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} F1: {val_metrics['f1_score']:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        # TensorBoard
        for k, v in train_metrics.items():
            writer.add_scalar(f"Train/{k}", v, epoch)
        for k, v in val_metrics.items():
            writer.add_scalar(f"Val/{k}", v, epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        # 历史记录
        history.log_epoch(epoch, train_metrics, val_metrics)

        # 学习率调度
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics["accuracy"])
            else:
                scheduler.step()

        # 保存最佳模型
        current_val_acc = val_metrics["accuracy"]
        is_best = current_val_acc > best_val_acc
        if is_best:
            best_val_acc = current_val_acc
            no_improve_count = 0
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_acc": best_val_acc,
                "config": config,
            }
            torch.save(checkpoint, checkpoint_dir / "best.pth")
            logger.info(f"⭐ 保存最佳模型 (val_acc={best_val_acc:.4f})")
        else:
            no_improve_count += 1

        # 定期保存
        if epoch % 10 == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_acc": best_val_acc,
                    "config": config,
                },
                checkpoint_dir / f"epoch_{epoch}.pth",
            )

        # Early Stopping
        if no_improve_count >= patience:
            logger.info(f"🛑 Early stopping at epoch {epoch}（{patience} 轮无提升）")
            break

    logger.info("=" * 60)
    logger.info(f"🎉 训练完成！最佳验证准确率: {best_val_acc:.4f}")
    logger.info(f"最佳模型: {checkpoint_dir / 'best.pth'}")
    logger.info("=" * 60)

    # 保存历史记录
    history.save(str(log_dir / "history.json"))

    # 绘制训练曲线
    plot_training_curves(
        {
            k: [v.get(k, 0) for epoch, v in sorted(history.train_metrics.items())]
            for k in ["loss", "accuracy", "f1_score"]
        },
        {
            k: [v.get(k, 0) for epoch, v in sorted(history.val_metrics.items())]
            for k in ["loss", "accuracy", "f1_score"]
        },
        save_path=str(log_dir / "training_curves.png"),
    )

    # 最终验证集评估
    logger.info("📋 最终验证集评估...")
    _, final_tracker = validate(model, val_loader, criterion, device, epochs, logger)
    cm = final_tracker.get_confusion_matrix()
    plot_confusion_matrix(cm, class_names, save_path=str(log_dir / "confusion_matrix.png"))
    logger.info(f"\n{final_tracker.get_classification_report()}")

    # 二分类 ROC 曲线
    roc_data = final_tracker.get_roc_data()
    if roc_data:
        fpr, tpr, _ = roc_data
        plot_roc_curve(fpr, tpr, best_val_acc, save_path=str(log_dir / "roc_curve.png"))

    writer.close()
    logger.info("✅ 训练全部完成！")


if __name__ == "__main__":
    import logging
    main()
