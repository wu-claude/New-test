"""
Predict — 模型推理脚本
支持单张图片推理和批量推理，输出预测类别与置信度。

用法:
    python predict.py --image path/to/image.jpg
    python predict.py --image_dir data/medical_images/test/ --batch
    python predict.py --checkpoint checkpoints/best.pth --image path/to/image.jpg
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import CustomCNN
from models.resnet import build_model
from data.transforms import build_inference_transform
from utils.logger import setup_logger
from train import get_device, create_model, load_config


class MedicalImagePredictor:
    """医学影像分类推理器。"""

    def __init__(
        self,
        checkpoint_path: str,
        config_path: str = "config/config.yaml",
        device: str = "auto",
    ):
        self.config = load_config(config_path)
        self.device = get_device(device)
        self.class_names = self._get_class_names()

        # 构建模型
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        saved_config = checkpoint.get("config", self.config)
        num_classes = len(self.class_names)

        self.model = create_model(saved_config, num_classes)
        self.model.load_state_dict(checkpoint["state_dict"] if "state_dict" in checkpoint
                                   else checkpoint["model_state_dict"])
        self.model = self.model.to(self.device)
        self.model.eval()

        # 图像变换
        image_size = self.config.get("data", {}).get("image_size", 224)
        self.transform = build_inference_transform(image_size)

        print(f"✅ 推理器初始化完成（类别: {self.class_names}）")

    def _get_class_names(self) -> list:
        """从配置或数据集目录推断类别名称。"""
        names = self.config.get("data", {}).get("class_names")
        if names:
            return names
        # 默认二分类
        return ["正常", "病变"]

    @torch.no_grad()
    def predict(self, image_path: str) -> dict:
        """对单张图片进行预测。

        Args:
            image_path: 图片文件路径

        Returns:
            {"class_name": str, "confidence": float, "probabilities": dict}
        """
        img = Image.open(image_path).convert("RGB")
        input_tensor = self.transform(img).unsqueeze(0).to(self.device)

        outputs = self.model(input_tensor)
        probs = torch.softmax(outputs, dim=1).squeeze(0)

        pred_idx = torch.argmax(probs).item()
        confidence = probs[pred_idx].item()

        probabilities = {
            self.class_names[i]: round(probs[i].item(), 4)
            for i in range(len(self.class_names))
        }

        return {
            "filename": Path(image_path).name,
            "class_name": self.class_names[pred_idx],
            "class_idx": pred_idx,
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
        }

    @torch.no_grad()
    def predict_batch(self, image_paths: list) -> list:
        """批量预测多张图片。"""
        results = []
        for path in image_paths:
            try:
                result = self.predict(path)
                results.append(result)
            except Exception as e:
                results.append({"filename": Path(path).name, "error": str(e)})
        return results


def main():
    parser = argparse.ArgumentParser(description="Medical Image Classifier Inference")
    parser.add_argument("--image", type=str, default=None, help="单张图片路径")
    parser.add_argument("--image_dir", type=str, default=None, help="批量推理目录")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pth", help="模型路径")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="配置文件路径")
    parser.add_argument("--top_k", type=int, default=3, help="输出 Top-K 结果")
    args = parser.parse_args()

    if not args.image and not args.image_dir:
        print("❌ 请指定 --image 或 --image_dir")
        sys.exit(1)

    predictor = MedicalImagePredictor(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
    )

    if args.image:
        result = predictor.predict(args.image)
        print(f"\n📷 预测结果: {result['filename']}")
        print(f"   类别: {result['class_name']} (idx={result['class_idx']})")
        print(f"   置信度: {result['confidence']:.4f}")
        print(f"   所有类别概率:")
        for cls, prob in result["probabilities"].items():
            print(f"     - {cls}: {prob:.4f}")

    if args.image_dir:
        img_dir = Path(args.image_dir)
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm"}
        image_paths = [
            str(p) for p in img_dir.rglob("*")
            if p.suffix.lower() in extensions
        ]

        if not image_paths:
            print(f"❌ 目录中未找到图片: {args.image_dir}")
            sys.exit(1)

        print(f"\n📁 批量推理: {len(image_paths)} 张图片")

        results = predictor.predict_batch(image_paths)

        # 按置信度排序
        valid_results = [r for r in results if "error" not in r]
        valid_results.sort(key=lambda x: x["confidence"], reverse=True)

        print(f"\n{'Filename':<30} {'Prediction':<15} {'Confidence':<10}")
        print("-" * 60)
        for r in valid_results:
            print(f"{r['filename']:<30} {r['class_name']:<15} {r['confidence']:<10.4f}")

        # 统计分布
        from collections import Counter
        counter = Counter(r["class_name"] for r in valid_results)
        print(f"\n📊 预测分布:")
        for cls, count in counter.most_common():
            print(f"   {cls}: {count} ({count / len(valid_results) * 100:.1f}%)")


if __name__ == "__main__":
    main()
