"""
Evaluate — 模型评估脚本
在测试集上加载训练好的模型并输出完整评估报告，
包含混淆矩阵、ROC 曲线和分类报告。

用法:
    python evaluate.py --checkpoint checkpoints/best.pth
    python evaluate.py --checkpoint checkpoints/best.pth --config config/config.yaml --split test
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import MedicalImageDataset, create_dataloaders
from data.transforms import build_val_transform
from models.cnn import CustomCNN
from models.resnet import build_model
from utils.metrics import MetricsTracker
from utils.logger import setup_logger
from utils.visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_sample_predictions,
)
from train import get_device, create_model, load_config


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list,
    logger,
    output_dir: str,
    save_visualizations: bool = True,
):
    """在 DataLoader 上评估模型，输出完整指标与可视化。"""
    model.eval()
    tracker = MetricsTracker(num_classes=len(class_names), class_names=class_names)

    for images, labels, filenames in dataloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        tracker.update(outputs, labels, loss.item())

    metrics = tracker.compute()
    cm = tracker.get_confusion_matrix()
    report = tracker.get_classification_report()

    # 输出评估结果
    logger.info("=" * 60)
    logger.info("📋 评估结果")
    logger.info("=" * 60)
    logger.info(f"Loss:     {metrics['loss']:.4f}")
    logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Precision:{metrics['precision']:.4f}")
    logger.info(f"Recall:   {metrics['recall']:.4f}")
    logger.info(f"F1 Score: {metrics['f1_score']:.4f}")
    if "roc_auc" in metrics:
        logger.info(f"ROC AUC:  {metrics['roc_auc']:.4f}")
    logger.info(f"\n{report}")

    # 可视化保存
    if save_visualizations:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        plot_confusion_matrix(cm, class_names, save_path=str(out_dir / "confusion_matrix.png"))

        roc_data = tracker.get_roc_data()
        if roc_data:
            fpr, tpr, _ = roc_data
            plot_roc_curve(
                fpr, tpr, metrics.get("roc_auc", metrics["accuracy"]),
                save_path=str(out_dir / "roc_curve.png"),
            )

        # 采样展示预测结果
        all_images = []
        for images, labels, _ in dataloader:
            all_images.append(images.cpu().numpy())
            if len(all_images) * images.size(0) >= 16:
                break
        if all_images:
            sample_images = np.concatenate(all_images)[:16]
            plot_sample_predictions(
                sample_images,
                tracker.all_labels[:16],
                tracker.all_preds[:16],
                class_names,
                save_path=str(out_dir / "sample_predictions.png"),
            )

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate Medical Image Classifier")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型 checkpoint 路径")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="配置文件路径")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="评估集")
    parser.add_argument("--output", type=str, default=None, help="输出目录")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)
    device = get_device(config["training"].get("device", "auto"))
    output_dir = args.output or config.get("evaluation", {}).get("output_dir", "runs/eval")

    logger = setup_logger("eval", log_dir=str(Path(output_dir).parent))
    logger.info(f"📦 加载 checkpoint: {args.checkpoint}")

    # 加载 checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    saved_config = checkpoint.get("config", config)

    # 构建模型
    model = create_model(saved_config, 2)  # num_classes 将在下方修正
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    logger.info(f"✅ 模型加载成功（最佳 epoch: {checkpoint.get('epoch', '?')}）")

    # 构建数据
    val_transform = build_val_transform(config)
    _, val_loader, test_loader = create_dataloaders(config, val_transform, val_transform)
    dataloader = test_loader if args.split == "test" else val_loader

    if dataloader is None:
        logger.error(f"❌ {args.split} 集未找到")
        sys.exit(1)

    dataset = dataloader.dataset
    class_names = dataset.classes
    num_classes = len(class_names)

    # 重新构建模型（修正类别数）
    model = create_model(saved_config, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    import numpy as np  # noqa: used in visualization

    evaluate(model, dataloader, criterion, device, class_names, logger, output_dir)


if __name__ == "__main__":
    import logging
    import numpy as np
    main()
