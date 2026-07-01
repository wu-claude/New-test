"""
Metrics — 分类评估指标计算模块
支持 Accuracy、Precision、Recall、F1-Score、Confusion Matrix、ROC-AUC。
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    classification_report,
)
from typing import Dict, List, Optional, Tuple


class MetricsTracker:
    """训练/验证过程中的指标跟踪器。"""

    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.reset()

    def reset(self):
        self.all_preds: List[int] = []
        self.all_labels: List[int] = []
        self.all_probs: List[np.ndarray] = []  # softmax 概率
        self.loss_sum = 0.0
        self.num_samples = 0

    def update(
        self,
        outputs: torch.Tensor,
        labels: torch.Tensor,
        loss: float = 0.0,
    ):
        """更新批次统计。

        Args:
            outputs: 模型输出 logits, shape [B, num_classes]
            labels:  真实标签, shape [B]
            loss:    当前批次 loss 值
        """
        probs = torch.softmax(outputs, dim=1).detach().cpu().numpy()
        preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()

        self.all_preds.extend(preds.tolist())
        self.all_labels.extend(labels.cpu().numpy().tolist())
        self.all_probs.extend(probs)
        self.loss_sum += loss * outputs.size(0)
        self.num_samples += outputs.size(0)

    def compute(self) -> Dict[str, float]:
        """计算所有分类指标。"""
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_preds)
        y_probs = np.array(self.all_probs)

        metrics: Dict[str, float] = {
            "loss": self.loss_sum / max(self.num_samples, 1),
            "accuracy": accuracy_score(y_true, y_pred),
        }

        # 二分类特有指标
        if self.num_classes == 2:
            metrics["precision"] = precision_score(y_true, y_pred, average="binary", zero_division=0)
            metrics["recall"] = recall_score(y_true, y_pred, average="binary", zero_division=0)
            metrics["f1_score"] = f1_score(y_true, y_pred, average="binary", zero_division=0)
            try:
                metrics["roc_auc"] = roc_auc_score(y_true, y_probs[:, 1])
            except ValueError:
                metrics["roc_auc"] = 0.5  # 单类别时默认
        else:
            # 多分类宏平均
            metrics["precision"] = precision_score(y_true, y_pred, average="macro", zero_division=0)
            metrics["recall"] = recall_score(y_true, y_pred, average="macro", zero_division=0)
            metrics["f1_score"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
            try:
                metrics["roc_auc"] = roc_auc_score(
                    y_true, y_probs, multi_class="ovr"
                )
            except ValueError:
                metrics["roc_auc"] = 0.5

        return metrics

    def get_confusion_matrix(self) -> np.ndarray:
        """返回混淆矩阵。"""
        return confusion_matrix(self.all_labels, self.all_preds)

    def get_classification_report(self) -> str:
        """返回文本格式的分类报告。"""
        return classification_report(
            self.all_labels,
            self.all_preds,
            target_names=self.class_names,
            digits=4,
        )

    def get_roc_data(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """返回 ROC 曲线数据 (fpr, tpr, thresholds)，仅二分类。"""
        if self.num_classes != 2:
            return None
        y_true = np.array(self.all_labels)
        y_probs = np.array(self.all_probs)[:, 1]
        return roc_curve(y_true, y_probs)
