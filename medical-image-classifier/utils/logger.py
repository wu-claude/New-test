"""
Logger — 训练日志模块
使用 TensorBoard 记录训练指标并保存日志文件。
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional


def setup_logger(
    name: str = "medical_classifier",
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """配置日志记录器，同时输出到控制台和文件。

    Args:
        name:    日志记录器名称
        log_dir: 日志文件保存目录
        level:   日志级别

    Returns:
        配置好的 Logger 实例
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s", datefmt="%H:%M:%S"
    )
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    # 文件 handler
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            log_path / f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_fmt)
        logger.addHandler(file_handler)

    return logger


class History:
    """训练历史记录工具，支持指标追踪与序列化。"""

    def __init__(self):
        self.epochs: int = 0
        self.train_metrics: Dict[int, Dict[str, float]] = {}
        self.val_metrics: Dict[int, Dict[str, float]] = {}
        self.best_val_metric: float = 0.0
        self.best_epoch: int = -1

    def log_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
    ):
        """记录一轮训练的指标。"""
        self.epochs = epoch
        self.train_metrics[epoch] = train_metrics
        self.val_metrics[epoch] = val_metrics

        val_acc = val_metrics.get("accuracy", 0)
        if val_acc > self.best_val_metric:
            self.best_val_metric = val_acc
            self.best_epoch = epoch

    def save(self, path: str):
        """将历史记录保存为 JSON 文件。"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "best_epoch": self.best_epoch,
            "best_val_metric": self.best_val_metric,
            "epochs": self.epochs,
            "train_metrics": {str(k): v for k, v in self.train_metrics.items()},
            "val_metrics": {str(k): v for k, v in self.val_metrics.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"📊 历史记录已保存 → {path}")

    @classmethod
    def load(cls, path: str) -> "History":
        """从 JSON 文件加载历史记录。"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        history = cls()
        history.best_epoch = data["best_epoch"]
        history.best_val_metric = data["best_val_metric"]
        history.epochs = data["epochs"]
        history.train_metrics = {int(k): v for k, v in data["train_metrics"].items()}
        history.val_metrics = {int(k): v for k, v in data["val_metrics"].items()}
        return history
