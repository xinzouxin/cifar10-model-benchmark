# CIFAR-10 Models Benchmark (CNN vs Transformer)

本项目在 CIFAR-10 数据集上**从零开始（Training from Scratch）**训练并评估了 5 种经典的图像分类模型，包含传统 CNN、引入注意力机制的 CNN 以及前沿的 Transformer 架构。旨在探究不同架构在中小规模数据集上的性能差异。

## 📊 实验结果汇总

所有模型均在相同的数据增强策略（RandomCrop, HorizontalFlip）下训练，最终在测试集上的表现如下：

| 模型名称 | 架构类型 | 测试 Loss | 测试 Acc | 备注/特点 |
| :--- | :--- | :--- | :--- | :--- |
| **ResNet18** | CNN | 0.2072 | **94.45%** | 🥇 表现最优，特征提取能力极强，收敛稳定 |
| **ResNet18 + CBAM** | CNN + Attention | 0.2187 | 94.20% | 🥈 引入注意力机制，但训练存在一定震荡 |
| **ConvNeXt (Mini)** | 现代 CNN | 0.4904 | 90.67% | 🥉 7x7 深度可分离卷积，但容易出现轻微过拟合 |
| **Swin Transformer** | Transformer | 0.5818 | 86.27% | 训练 100 轮，严重过拟合，小数据集受限 |
| **Vision Transformer** | Transformer | 0.5872 | 82.74% | 缺乏归纳偏置，数据量不足以支撑从零训练 |

> **核心结论**：在 CIFAR-10 这样的小分辨率、少样本数据集上，传统 CNN（如 ResNet18）凭借其平移不变性和局部性等归纳偏置，依然是性价比最高、最稳定的选择。Transformer 类模型由于缺乏数据量支撑，从零训练极难达到理想效果。

## 🚀 快速开始

### 1. 环境准备
```bash
pip install -r requirements.txt