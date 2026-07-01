"""
Visualization — 训练可视化工具
支持训练曲线、混淆矩阵、ROC 曲线、特征可视化等。
"""

import matplotlib
matplotlib.use("Agg")  # 非交互后端，适配服务器

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 中文字体配置
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_training_curves(
    train_metrics: Dict[str, List[float]],
    val_metrics: Dict[str, List[float]],
    save_path: str,
    metric_names: Optional[List[str]] = None,
):
    """绘制训练/验证指标变化曲线。

    Args:
        train_metrics: 训练指标字典 {名称: 列表}
        val_metrics:   验证指标字典 {名称: 列表}
        save_path:     图片保存路径
        metric_names:  要绘制的指标列表（默认全部）
    """
    metric_names = metric_names or list(train_metrics.keys())
    n_metrics = len(metric_names)
    epochs = range(1, len(list(train_metrics.values())[0]) + 1)

    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 4))
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metric_names):
        ax.plot(epochs, train_metrics.get(metric, []), "b-", label="Train", linewidth=2)
        ax.plot(epochs, val_metrics.get(metric, []), "r-", label="Val", linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.upper())
        ax.set_title(f"{metric.upper()} Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 训练曲线已保存 → {save_path}")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: str,
    title: str = "Confusion Matrix",
):
    """绘制混淆矩阵热力图。

    Args:
        cm:          混淆矩阵 (num_classes × num_classes)
        class_names: 类别名称列表
        save_path:   保存路径
        title:       图表标题
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )
    plt.title(title, fontsize=14)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 混淆矩阵已保存 → {save_path}")


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    save_path: str,
):
    """绘制 ROC 曲线（二分类）。

    Args:
        fpr:      假阳性率
        tpr:      真阳性率
        roc_auc:  AUC 值
        save_path: 保存路径
    """
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, "b-", linewidth=2, label=f"ROC (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.7, label="Random")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 ROC 曲线已保存 → {save_path}")


def plot_sample_predictions(
    images: np.ndarray,
    true_labels: List[int],
    pred_labels: List[int],
    class_names: List[str],
    save_path: str,
    max_samples: int = 16,
):
    """展示部分样本的预测结果对比。

    Args:
        images:      图像数据 [N, H, W, C] 或 [N, C, H, W]
        true_labels: 真实标签
        pred_labels: 预测标签
        class_names: 类别名称
        save_path:   保存路径
        max_samples: 最多展示样本数
    """
    n = min(len(images), max_samples)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten() if rows > 1 else [axes] if cols > 1 else [axes]

    for i in range(n):
        ax = axes[i]
        img = images[i]
        # 若为 CHW 格式则转为 HWC
        if img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        # 反归一化（粗略）
        img = np.clip(img * 0.225 + 0.485, 0, 1)

        color = "green" if true_labels[i] == pred_labels[i] else "red"
        ax.imshow(img)
        ax.set_title(
            f"True: {class_names[true_labels[i]]}\nPred: {class_names[pred_labels[i]]}",
            color=color,
            fontsize=9,
        )
        ax.axis("off")

    # 隐藏多余的子图
    for i in range(n, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"🖼️ 预测结果可视化已保存 → {save_path}")
