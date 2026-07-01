"""Unit tests for Medical Image Classifier components."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml
from models.cnn import CustomCNN
from models.resnet import build_model
from data.transforms import build_train_transform, build_val_transform
from utils.metrics import MetricsTracker


class TestModels(unittest.TestCase):
    """模型定义测试"""

    def setUp(self):
        self.batch_size = 4
        self.num_classes = 2
        self.input_shape = (3, 224, 224)

    def test_custom_cnn_forward(self):
        model = CustomCNN(num_classes=self.num_classes)
        dummy = torch.randn(self.batch_size, *self.input_shape)
        out = model(dummy)
        self.assertEqual(out.shape, (self.batch_size, self.num_classes))

    def test_custom_cnn_feature_vector(self):
        model = CustomCNN(num_classes=self.num_classes)
        dummy = torch.randn(self.batch_size, *self.input_shape)
        features = model.get_feature_vector(dummy)
        self.assertEqual(features.dim(), 2)

    def test_resnet18_forward(self):
        model = build_model("resnet18", num_classes=2, pretrained=False)
        dummy = torch.randn(self.batch_size, *self.input_shape)
        out = model(dummy)
        self.assertEqual(out.shape, (self.batch_size, 2))

    def test_resnet50_forward(self):
        model = build_model("resnet50", num_classes=2, pretrained=False)
        dummy = torch.randn(self.batch_size, *self.input_shape)
        out = model(dummy)
        self.assertEqual(out.shape, (self.batch_size, 2))

    def test_freeze_backbone(self):
        model = build_model("resnet50", num_classes=2, pretrained=False, freeze_backbone=True)
        for name, param in model.named_parameters():
            if "fc" not in name:
                self.assertFalse(param.requires_grad)

    def test_densenet_forward(self):
        model = build_model("densenet121", num_classes=2, pretrained=False)
        dummy = torch.randn(self.batch_size, *self.input_shape)
        out = model(dummy)
        self.assertEqual(out.shape, (self.batch_size, 2))


class TestTransforms(unittest.TestCase):
    """数据增强变换测试"""

    def setUp(self):
        self.config = {
            "data": {"image_size": 224},
            "augmentation": {
                "train": {
                    "random_resized_crop": {"scale": [0.8, 1.0], "ratio": [0.75, 1.333]},
                    "random_horizontal_flip": 0.5,
                    "random_rotation": 15,
                    "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.1, "hue": 0.1},
                    "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                },
                "val": {
                    "resize": 256,
                    "center_crop": 224,
                    "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                },
            },
        }

    def test_train_transform(self):
        transform = build_train_transform(self.config)
        self.assertIsNotNone(transform)

    def test_val_transform(self):
        transform = build_val_transform(self.config)
        self.assertIsNotNone(transform)


class TestMetrics(unittest.TestCase):
    """指标计算测试"""

    def setUp(self):
        self.num_classes = 2
        self.tracker = MetricsTracker(num_classes=self.num_classes)

    def test_binary_metrics(self):
        outputs = torch.tensor([[2.0, -1.0], [-1.0, 2.0], [1.0, -1.0], [-1.0, 1.0]])
        labels = torch.tensor([0, 1, 0, 1])
        self.tracker.update(outputs, labels, loss=0.5)
        metrics = self.tracker.compute()
        self.assertIn("accuracy", metrics)
        self.assertIn("f1_score", metrics)
        self.assertIn("roc_auc", metrics)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_reset(self):
        outputs = torch.tensor([[1.0, -1.0]])
        labels = torch.tensor([0])
        self.tracker.update(outputs, labels, loss=0.3)
        self.tracker.reset()
        self.assertEqual(len(self.tracker.all_preds), 0)


class TestConfig(unittest.TestCase):
    """配置文件加载测试"""

    def test_config_loading(self):
        config_path = PROJECT_ROOT / "config" / "config.yaml"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            self.assertIn("data", config)
            self.assertIn("model", config)
            self.assertIn("training", config)
            self.assertIn("augmentation", config)


if __name__ == "__main__":
    unittest.main(verbosity=2)
