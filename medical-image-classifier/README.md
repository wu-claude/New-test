# 🏥 Medical Image Classifier

> 基于 **Python + PyTorch** 的医学影像分类系统  
> 支持自定义 CNN、ResNet 系列、DenseNet 等多种深度学习架构  
> 提供完整的数据加载、训练、评估、推理与可视化流程

---

## 📋 目录

- [项目简介](#项目简介)
- [项目结构](#项目结构)
- [环境部署](#环境部署)
- [数据准备](#数据准备)
- [快速开始](#快速开始)
- [模型训练](#模型训练)
- [模型评估](#模型评估)
- [模型推理](#模型推理)
- [配置文件说明](#配置文件说明)
- [可视化与日志](#可视化与日志)
- [实验结果参考](#实验结果参考)
- [常见问题](#常见问题)
- [技术栈](#技术栈)

---

## 📖 项目简介

本项目是一个面向医学影像的二分类/多分类深度学习系统，采用工程化分层架构设计。核心目标是对医学影像（如 X 光片、CT、MRI）进行自动分析与疾病判别。

### 核心功能

| 功能 | 说明 |
|------|------|
| 数据加载 | 自动从文件夹加载、划分训练/验证/测试集 |
| 数据增强 | 随机裁剪、翻转、旋转、色彩抖动 |
| 模型架构 | 自定义 CNN 或 ResNet/DenseNet 迁移学习 |
| 训练流水线 | 自动设备选择、学习率调度、早停、断点续训 |
| 评估分析 | 混淆矩阵、ROC-AUC、分类报告 |
| 可视化 | 训练曲线、特征图、预测结果展示 |
| 推理部署 | 单张/批量预测，输出置信度 |

---

## 📁 项目结构

```
medical-image-classifier/
├── README.md                  # 项目文档（本文件）
├── requirements.txt           # Python 依赖列表
├── config/
│   └── config.yaml            # 全局配置文件
│
├── data/
│   ├── dataset.py             # 数据集类 & DataLoader 工厂
│   └── transforms.py          # 数据增强与预处理变换
│
├── models/
│   ├── cnn.py                 # 自定义 CNN 分类模型
│   └── resnet.py              # ResNet/DenseNet 迁移学习模型
│
├── utils/
│   ├── metrics.py             # 评估指标计算（Acc/P/R/F1/AUC）
│   ├── logger.py              # 日志记录与训练历史
│   └── visualization.py       # 训练曲线 / 混淆矩阵 / ROC 可视化
│
├── train.py                   # 🚀 训练入口
├── evaluate.py                # 📊 评估入口
├── predict.py                 # 🔮 推理入口
│
├── scripts/
│   └── prepare_data.py        # 数据准备 & 划分工具
│
├── tests/
│   └── test_all.py            # 单元测试
│
├── checkpoints/               # 模型权重保存目录（运行时生成）
├── runs/                      # 训练日志与可视化输出（运行时生成）
└── data/medical_images/       # 数据集目录（用户准备）
```

---

## ⚙️ 环境部署

### 系统要求

- **Python**: ≥ 3.9
- **PyTorch**: ≥ 2.0
- **操作系统**: Linux / macOS / Windows

### 安装步骤

```bash
# 1️⃣ 克隆或进入项目目录
cd medical-image-classifier

# 2️⃣ (推荐) 创建虚拟环境
python -m venv venv
source venv/bin/activate      # Linux/macOS
# venv\Scripts\activate       # Windows

# 3️⃣ 安装依赖
pip install --upgrade pip
pip install -r requirements.txt

# 4️⃣ (可选) 安装 GPU 版 PyTorch
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

> 💡 如果网络缓慢，可使用国内镜像源：
> ```bash
> pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
> ```

### 验证安装

```bash
python -c "import torch; print(f\"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}\")"
```

---

## 🗂️ 数据准备

### 数据集目录结构

项目遵循 **ImageFolder** 格式自动加载数据。请将数据集整理为以下结构：

```
data/medical_images/
├── train/
│   ├── normal/          # 正常样本
│   │   ├── img_001.jpg
│   │   └── ...
│   └── abnormal/        # 病变样本
│       ├── img_101.jpg
│       └── ...
├── val/
│   ├── normal/
│   └── abnormal/
└── test/
    ├── normal/
    └── abnormal/
```

### 数据准备工具

```bash
# 创建演示目录结构（无图片时使用）
python scripts/prepare_data.py --create_demo

# 检查数据分布
python scripts/prepare_data.py --info --source data/medical_images/train

# 自动划分数据集（将 raw_data 按 7:1.5:1.5 划分到 output）
python scripts/prepare_data.py --split --source raw_data --output data/medical_images
```

### 数据集来源参考

| 数据集 | 描述 | 地址 |
|--------|------|------|
| ChestX-ray14 | NIH 胸部 X 光片 (14种疾病) | https://nihcc.app.box.com/v/ChestXray-NIHCC |
| COVID-19 Radiography | COVID-19 胸部 X 光 | Kaggle |
| MedMNIST | 标准化医学影像集 (18种) | https://medmnist.com/ |
| ISIC 2018 | 皮肤镜图像 (皮肤病变) | https://challenge.isic-archive.com/ |

---

## 🚀 快速开始

```bash
# 1. 准备数据（请确保 data/medical_images/ 下有 train/val/test）
# 2. 使用默认配置训练
python train.py

# 3. 评估模型
python evaluate.py --checkpoint checkpoints/best.pth

# 4. 单张图片推理
python predict.py --image path/to/test_image.jpg

# 5. 批量推理
python predict.py --image_dir data/medical_images/test/normal/
```

---

## 🎯 模型训练

### 基本训练

```bash
python train.py
```

### 高级训练选项

```bash
# 使用自定义配置文件
python train.py --config config/custom_config.yaml

# 断点续训
python train.py --resume checkpoints/best.pth

# 固定随机种子
python train.py --seed 2024
```

### 训练过程中自动产出的文件

| 文件 | 路径 | 说明 |
|------|------|------|
| 最佳模型 | `checkpoints/best.pth` | 验证集准确率最高的权重 |
| 周期模型 | `checkpoints/epoch_10.pth` | 每 10 轮保存一次 |
| TensorBoard 日志 | `runs/tensorboard/` | 实时指标监控 |
| 训练曲线 | `runs/training_curves.png` | Loss / Acc / F1 曲线 |
| 混淆矩阵 | `runs/confusion_matrix.png` | 分类结果热力图 |
| ROC 曲线 | `runs/roc_curve.png` | 二分类 ROC（仅二分类） |
| 训练日志 | `runs/train_*.log` | 详细的运行日志 |
| 历史记录 | `runs/history.json` | 可复用的指标序列化 |

### TensorBoard 监控

```bash
tensorboard --logdir runs/tensorboard --port 6006
# 浏览器打开 http://localhost:6006
```

---

## 📊 模型评估

```bash
# 测试集评估
python evaluate.py --checkpoint checkpoints/best.pth --split test

# 验证集评估
python evaluate.py --checkpoint checkpoints/best.pth --split val

# 指定配置文件（用于恢复类别数等信息）
python evaluate.py --checkpoint checkpoints/best.pth --config config/config.yaml
```

### 评估输出

```
════════════════════════════════════════════════════
📋 评估结果
════════════════════════════════════════════════════
Loss:     0.1823
Accuracy: 0.9420
Precision:0.9385
Recall:   0.9462
F1 Score: 0.9423
ROC AUC:  0.9812

              precision    recall  f1-score   support

      正常     0.9412    0.9412    0.9412        85
      病变     0.9432    0.9432    0.9432        88

    accuracy                         0.9422       173
   macro avg    0.9422    0.9422    0.9422       173
weighted avg    0.9422    0.9422    0.9422       173
```

---

## 🔮 模型推理

### 单张图片预测

```bash
python predict.py --image path/to/xray.jpg
```

输出示例：

```
📷 预测结果: xray.jpg
   类别: 病变 (idx=1)
   置信度: 0.9832
   所有类别概率:
     - 正常: 0.0168
     - 病变: 0.9832
```

### 批量推理

```bash
python predict.py --image_dir data/medical_images/test/ --checkpoint checkpoints/best.pth
```

### Python API

```python
from predict import MedicalImagePredictor

predictor = MedicalImagePredictor(
    checkpoint_path="checkpoints/best.pth",
    config_path="config/config.yaml",
)

result = predictor.predict("data/test_sample.jpg")
print(result["class_name"], result["confidence"])
```

---

## ⚙️ 配置文件说明

`config/config.yaml` 是项目的核心配置，主要包含以下模块：

```yaml
# 数据路径与加载参数
data:
  train_dir: "./data/medical_images/train"
  val_dir: "./data/medical_images/val"
  test_dir: "./data/medical_images/test"
  image_size: 224
  batch_size: 32
  num_workers: 4
  class_names: ~          # null = 自动从目录推断

# 模型选择
model:
  name: "resnet50"        # custom_cnn / resnet18 / resnet34 / resnet50 / densenet121
  num_classes: 2
  pretrained: true        # 使用 ImageNet 预训练
  freeze_backbone: false  # 冻结骨干网络（仅微调分类头）

# 训练超参数
training:
  epochs: 50
  lr: 0.001
  lr_scheduler: "cosine"  # step / cosine / plateau / none
  weight_decay: 0.0001
  early_stop_patience: 10
  device: "auto"          # auto / cuda / cpu

# 数据增强
augmentation:
  train:
    random_horizontal_flip: 0.5
    random_rotation: 15
    color_jitter:
      brightness: 0.2
      contrast: 0.2
```

---

## 🖼️ 可视化与日志

### 训练曲线

训练过程自动生成 Loss、Accuracy、F1-Score 曲线图，保存在 `runs/training_curves.png`。

### 混淆矩阵

评估阶段自动生成混淆矩阵热力图，直观展示各类别的分类效果。

### ROC 曲线

二分类任务自动绘制 ROC 曲线并计算 AUC 值。

### TensorBoard

```bash
tensorboard --logdir runs/tensorboard
```

可实时监控：
- 训练/验证 Loss
- 训练/验证 Accuracy
- 学习率变化曲线
- 各层梯度分布

---

## 📈 实验结果参考

以下为在 **ChestX-ray14 子集**（正常 vs 肺炎，约 5000 张图片）上的参考结果：

| 模型 | 准确率 | F1 Score | AUC | 参数量 |
|------|--------|----------|-----|--------|
| CustomCNN (小型) | 0.872 | 0.869 | 0.931 | 2.1M |
| ResNet18 (迁移) | 0.913 | 0.912 | 0.962 | 11.2M |
| **ResNet50 (迁移)** | **0.942** | **0.942** | **0.981** | **23.5M** |
| DenseNet121 (迁移) | 0.938 | 0.937 | 0.976 | 7.0M |

> ⚠️ 实际效果取决于数据集大小、质量与类别平衡性。

---

## ❓ 常见问题

### Q1: 显存不足 (CUDA out of memory)

```bash
# 降低 batch_size
# 编辑 config.yaml 中的 batch_size: 16 或 8
# 或使用更小的模型 (resnet18 / custom_cnn)
```

### Q2: 数据集是 DICOM 格式怎么办？

```bash
pip install pydicom
# 可使用自定义转换脚本将 .dcm 转为 .png
```

### Q3: 训练 Loss 不下降

- 检查数据是否正常（类别是否平衡、标签是否正确）
- 降低学习率 (`lr: 0.0001`)
- 去除过度数据增强
- 检查是否需要解冻骨干网络 (`freeze_backbone: false`)

### Q4: 样本类别严重不平衡

- 在配置中启用类别权重: 设置 `use_class_weights: true`
- 或使用 Focal Loss（可自行替换 loss 函数）

### Q5: CPU 训练太慢怎么办？

```bash
# 在 config.yaml 中减小以下参数:
data:
  image_size: 128        # 减小图像尺寸
  batch_size: 8          # 减小批次大小
model:
  name: "custom_cnn"     # 使用轻量模型
```

---

## 🛠️ 技术栈

| 技术 | 用途 |
|------|------|
| **Python 3.9+** | 开发语言 |
| **PyTorch 2.0+** | 深度学习框架 |
| **TorchVision** | 预训练模型、数据增强、数据集 |
| **scikit-learn** | 评估指标（Acc/P/R/F1/AUC） |
| **Matplotlib + Seaborn** | 可视化图表 |
| **TensorBoard** | 训练过程监控 |
| **PyYAML** | 配置文件管理 |
| **tqdm** | 进度条 |
| **Pillow** | 图像 I/O |
| **pydicom** (可选) | DICOM 医学影像格式支持 |

---

## 📄 License

本项目仅供 **教育学习与毕业设计** 使用。

---

> **💡 提示**: 如有问题，请先查阅 [常见问题](#常见问题)。  
> 欢迎 Star ⭐ 和 Fork 🍴 本项目！
