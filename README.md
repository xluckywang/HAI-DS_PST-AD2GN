# PST-AD2GN for SDD

PST-AD2GN for SDD：共享编码器 `F_sh` 与私有编码器 `F_pr` 联合训练，测试时使用 `F_sh → C` 完成分类。

## 1. 模型结构

| 模块 | 说明 |
|---|---|
| `F_sh` | 共享编码器，Swin-Tiny，输出 48 维特征 |
| `F_pr` | 私有编码器，独立 Swin-Tiny，输出 48 维特征 |
| `C` | 线性分类器 `48 → 类别数`，测试时使用 |
| `Dec` | 从 `[F_sh; F_pr]` 重建源域图像 |
| `D` | 域判别器（48→100→1）及辅助类头（48→类别数） |
| `G` | 条件生成器，输入 `F_sh`、类别 one-hot 与 48 维噪声 |

训练损失：源域分类交叉熵、对抗损失（含梯度反转）、重建 MSE、共享/私有特征正交损失、类别条件 MMD。每个训练批次依次更新 `D`、`G` 和主网络（`F_sh`、`F_pr`、`C`、`Dec`）。

## 2. 项目结构

```text
.
├── adafn/
│   ├── data.py          # 图像读取、ImageNet 归一化与数据加载
│   ├── models.py        # F_sh、F_pr、C、Dec、D、G
│   ├── swin.py          # Swin-Tiny 实现
│   ├── losses.py        # 多核 MMD、类别条件 MMD
│   ├── trainer.py       # 训练循环
│   └── utils.py         # 参数配置、随机种子、权重初始化
├── checkpoints/
│   ├── Ours1/           # 主要模型配置权重
│   └── Ours2/           # γ=0.10 参数敏感性分析模型权重
├── data/                # 测试集目录（按类别子目录组织）
├── pretrained/
│   └── swin_tiny_patch4_window7_224.pth
├── train.py             # 训练入口
├── test.py              # 测试入口
├── requirements.txt
├── .gitattributes
└── .gitignore
```

## 3. 环境

推荐 Python ≥ 3.10，PyTorch ≥ 2.0（需与本机 CUDA 匹配）。

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## 4. 数据目录

数据路径均通过命令行显式传入，代码中不设置默认数据集路径。

```text
<source_dir>/<class_name>/*.jpg     # 有标签源域
<target_dir>/**/*.jpg               # 无标签目标域：支持平铺或类别子目录
<val_dir>/<class_name>/*.jpg        # 有标签验证集
<test_dir>/<class_name>/*.jpg       # 有标签测试集
```

数据约定：

- 源域：合成数据集，有标签；
- 目标域训练集：无标签数据，每类 30 张；训练代码不读取其标签，也不将目标域训练标签用于损失或梯度更新；
- 验证集：独立的有标签目标域验证集，每类 30 张（共 240 张）；用于每个 epoch 的验证、早停和最佳 checkpoint 选择；
- 测试集：有标签测试集，每类 240 张；仅在 `test.py` 中评估，不参与训练、早停或模型选择；
- 源域、验证集、测试集按类别子目录组织；目标域训练图像可放在平铺目录或任意类别子目录下。

图像按模型输入尺寸缩放为 RGB，并使用 ImageNet 均值/方差归一化。

## 5. 预训练权重

ImageNet-1K Swin-Tiny 预训练权重位于：

```text
pretrained/swin_tiny_patch4_window7_224.pth
```

该文件以及 `checkpoints/` 下的模型权重（`*.pt`）均使用 **Git LFS** 管理（见 `.gitattributes`）。克隆仓库时需安装 `git-lfs` 并执行 `git lfs pull`；也可从官方地址下载到上述路径：

```bash
wget -O pretrained/swin_tiny_patch4_window7_224.pth \
  https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth
```

## 6. 测试

测试入口为 `test.py`，使用训练好的权重对测试集进行一次性评估。`test.py` 从 checkpoint 目录加载 `F_sh.pt` 与 `C.pt`，输出 Accuracy、Macro Precision/Recall/F1、Macro ROC-AUC、Macro PR-AUC、分类报告、各类别指标和混淆矩阵。

提供的测试权重：

| 权重目录 | 说明 |
|---|---|
| `checkpoints/Ours1/` | 本文主要模型配置 |
| `checkpoints/Ours2/` | 表 11 参数敏感性分析中对抗对齐权重 γ=0.10 的模型配置 |

两种模型配置采用相同训练策略，均以验证集准确率作为早停和模型权重选择依据。`Ours2` 作为参数敏感性分析的补充结果，用于展示另一种超参数配置下模型的 ROC-AUC 和 PR-AUC 性能，而非采用 ROC-AUC 作为早停判据所选择的模型。

```bash
# Ours1：主要模型配置
python test.py \
  --checkpoint checkpoints/Ours1 \
  --test_dir <TEST_DIR> \
  --gpu 0 \
  --output_dir results/Ours1

# Ours2：γ=0.10 参数敏感性分析配置
python test.py \
  --checkpoint checkpoints/Ours2 \
  --test_dir <TEST_DIR> \
  --gpu 0 \
  --output_dir results/Ours2
```

测试输出：

```text
results/Ours1/  # 或 Ours2
├── metrics.json                 # accuracy、macro_*、macro_roc_auc、macro_pr_auc、per_class_auc、混淆矩阵等
├── classification_report.txt    # 分类报告与 AUC 汇总
└── confusion_matrix.png
```

若 checkpoint 中存在 `meta.json`，测试集标签按训练时的类别顺序映射；否则按测试目录类别名排序。`--gpu -1` 可使用 CPU 运行。

## 7. 训练

训练入口为 `train.py`。关键训练超参数（batch size、epochs、学习率及衰减、Adam β1/β2、G 学习率倍率、损失权重、早停耐心、随机种子）均不设默认值，需通过命令行显式传入。

```bash
python train.py \
  --source_dir <SOURCE_DIR> \
  --target_dir <TARGET_DIR> \
  --val_dir <VAL_DIR> \
  --batch_size <BATCH_SIZE> \
  --epochs <EPOCHS> \
  --lr <LR> \
  --lrd <LRD> \
  --beta1 <BETA1> \
  --beta2 <BETA2> \
  --g_lr_factor <G_LR_FACTOR> \
  --gamma <GAMMA> \
  --alpha <ALPHA> \
  --beta <BETA> \
  --delta <DELTA> \
  --earlystop_patience <PATIENCE> \
  --seed <SEED> \
  --pretrained_path pretrained/swin_tiny_patch4_window7_224.pth
```

训练过程：

- **学习率衰减**：`lr = base_lr / (1 + iteration × lrd)`；
- **G 学习率调度**：主网络与 `D` 使用 `lr`；`G` 首次更新使用 `lr × g_lr_factor`，之后与主网络按同一公式衰减；
- **每 epoch 验证**：在 `--val_dir` 上计算 Accuracy 与 Macro-F1；验证准确率提升时保存最佳 checkpoint；
- **早停**：连续 `--earlystop_patience` 个 epoch 验证准确率未提升则停止训练；
- 测试集不参与训练、早停或模型选择。

输出目录 `runs/<source_folder>_to_<target_folder>_<timestamp>/`：

```text
runs/.../
├── config.json
├── best_metrics.json    # 最佳验证准确率、最佳 epoch、是否早停
└── checkpoints/
    ├── F_sh.pt  F_pr.pt  C.pt  Dec.pt  D.pt  G.pt
    └── meta.json        # 类别名、图像尺寸、归一化方式
```

训练默认开启 Swin 梯度检查点及等价显存优化；如显存充足，可加 `--no_gradient_checkpointing` 关闭梯度检查点。
