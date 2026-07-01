"""
Prepare Data — 数据准备脚本
支持：数据集划分、下载示例数据、数据统计与分布检查。

用法:
    python scripts/prepare_data.py --info                          # 仅统计信息
    python scripts/prepare_data.py --split                         # 按比例划分
    python scripts/prepare_data.py --source raw_data --output data/medical_images
    python scripts/prepare_data.py --download_demo                 # 下载示例 Chest X-Ray 数据
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import MedicalImageDataset, split_dataset


def analyze_data(data_dir: str) -> None:
    """分析数据集分布与基本信息。"""
    data_path = Path(data_dir)

    if not data_path.exists():
        print(f"❌ 目录不存在: {data_dir}")
        return

    classes = sorted([d.name for d in data_path.iterdir() if d.is_dir()])

    if not classes:
        print(f"⚠️ 目录中没有找到类别子文件夹: {data_dir}")
        return

    print(f"\n📂 数据集路径: {data_path.resolve()}")
    print(f"📁 类别数: {len(classes)}")
    print(f"   类别列表: {classes}")
    print()

    for cls in classes:
        cls_path = data_path / cls
        images = sorted(
            p for p in cls_path.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        )
        print(f"   {cls:20s} → {len(images):5d} 张图片")

    print("\n✅ 数据分析完成")


def create_demo_structure(output_dir: str) -> None:
    """创建演示用目录结构和占位文件说明。"""
    base = Path(output_dir)
    for split in ["train", "val", "test"]:
        for cls in ["正常", "病变"]:
            (base / split / cls).mkdir(parents=True, exist_ok=True)

    readme = """# Medical Image Dataset - Demo Structure

## 目录结构
请将您的医学影像按以下结构放置:

data/medical_images/
├── train/
│   ├── 正常/     ← 放入正常样本图片 (PNG/JPG)
│   └── 病变/     ← 放入病变样本图片
├── val/
│   ├── 正常/
│   └── 病变/
└── test/
    ├── 正常/
    └── 病变/

## 数据格式
- 支持格式: .jpg, .jpeg, .png, .bmp, .tif, .tiff
- 无需统一文件名
- 每个类别至少 50 张图片以获得可参考的训练结果

## 数据来源参考
- ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC
- COVID-19 Radiography Database
- MedMNIST: https://medmnist.com/
"""
    (base / "README.txt").write_text(readme, encoding="utf-8")
    print(f"✅ 演示目录结构已创建 → {base}")
    print("   📌 请按照 README.txt 的说明放置您的图片数据")


def main():
    parser = argparse.ArgumentParser(description="Medical Image Data Preparation")
    parser.add_argument("--info", action="store_true", help="分析数据集信息")
    parser.add_argument("--split", action="store_true", help="划分数据集")
    parser.add_argument("--source", type=str, default="raw_data", help="原始数据路径")
    parser.add_argument("--output", type=str, default="data/medical_images", help="输出路径")
    parser.add_argument("--create_demo", action="store_true", help="创建演示目录结构")
    parser.add_argument("--train_ratio", type=float, default=0.7, help="训练集比例")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    if args.create_demo:
        create_demo_structure(args.output)
        return

    if args.info:
        analyze_data(args.source)
        return

    if args.split:
        print(f"📦 划分数据集: {args.source} → {args.output}")
        print(f"   比例: train={args.train_ratio}, val={args.val_ratio}, test={1 - args.train_ratio - args.val_ratio}")
        split_dataset(
            source_dir=args.source,
            output_dir=args.output,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        return

    # 无参数时显示帮助
    parser.print_help()


if __name__ == "__main__":
    main()
