# UAV LoveDA Reproduction: Base U-Net to Improved UDA Baseline

本项目用于复现和扩展 **LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation** 的 Urban/Rural 遥感语义分割实验。当前代码主线已经从普通 U-Net/SegNet 对比升级为：

```text
Base U-Net -> Pretrained ResNet-U-Net -> CBB-ResUNet -> MS-CBB-ResUNet -> Self-training UDA -> LoveDA paper baselines
```

其中 `unet` 是从零训练的基础模型，`resnet_unet` 是推荐的一天内出结果模型，`cbb_resnet_unet` 是针对 background bias 的 Class-Balanced Boundary-Aware ResNet-U-Net，`ms_cbb_resnet_unet` 是新增的多尺度上下文增强 CBB-ResUNet，`improved_unet` 是额外的 ASPP + Attention Gate + SE 结构改进模型，`segnet` 保留为辅助对比。

## 目录

```text
uav_loveda_unet_segnet/
├── scripts/
│   ├── prepare_loveda.py
│   ├── prepare_loveda_da.py
│   ├── train.py
│   ├── train_da_baseline.py
│   ├── generate_pseudo_labels.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── research_visualization.py
│   ├── compare_models.py
│   ├── build_loveda_paper_tables.py
│   └── generate_final_report.py
├── src/
│   ├── datasets/loveda.py
│   ├── models/
│   │   ├── unet.py
│   │   ├── improved_unet.py
│   │   ├── resnet_unet.py
│   │   ├── cbb_resnet_unet.py
│   │   ├── ms_cbb_resnet_unet.py
│   │   ├── segnet.py
│   │   └── build.py
│   └── utils/
│       ├── inference.py
│       ├── losses.py
│       ├── metrics.py
│       ├── tables.py
│       └── visualize.py
├── data/LoveDA/
├── outputs/
└── docs/loveda_reproduction_paper.md
```

## 环境

推荐：

```text
Python 3.10
PyTorch stable
CUDA 12.4 或 CUDA 11.8
GPU: RTX 4090 24GB / A100 40GB / L20 48GB / L40 48GB
```

安装：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

如果服务器 CUDA 驱动较旧，可改用：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

`resnet_unet` 和 `resnet50_unet` 第一次运行会下载 torchvision 的 ImageNet 预训练权重。如果云服务器不能联网，需要提前缓存权重。

## 数据准备

把 LoveDA 压缩包放在项目上一级或项目根目录：

```text
Train.zip
Val.zip
Test.zip
uav_loveda_unet_segnet/
```

生成普通监督训练 CSV：

```bash
python scripts/prepare_loveda.py --project_root .
```

输出：

```text
outputs/loveda_train.csv
outputs/loveda_val.csv
```

生成 LoveDA Urban/Rural domain adaptation CSV：

```bash
python scripts/prepare_loveda_da.py --project_root .
```

输出：

```text
outputs/domain_splits/urban_to_rural/source_train.csv
outputs/domain_splits/urban_to_rural/target_train_unlabeled.csv
outputs/domain_splits/urban_to_rural/oracle_train.csv
outputs/domain_splits/urban_to_rural/target_val.csv
outputs/domain_splits/rural_to_urban/source_train.csv
outputs/domain_splits/rural_to_urban/target_train_unlabeled.csv
outputs/domain_splits/rural_to_urban/oracle_train.csv
outputs/domain_splits/rural_to_urban/target_val.csv
```

## 标签协议

LoveDA 原始标签映射：

```text
0 -> 255 ignore_index
1-7 -> 0-6
```

模型输出：

```text
num_classes = 7
```

损失函数：

```python
torch.nn.CrossEntropyLoss(ignore_index=255)
```

类别名：

```text
Background, Building, Road, Water, Barren, Forest, Agriculture
```

## Checkpoint 与推理预处理

`evaluate.py`、`predict.py` 和 `research_visualization.py` 默认按以下优先级自动选择 checkpoint，并在日志中打印实际加载路径：

```text
outputs/<model>/best_miou.pth
outputs/<model>/best.pth
文件名包含 best 的 .pth
outputs/<model>/last.pth
其他 .pth
```

训练、评估、预测和科研可视化统一使用 ImageNet mean/std：

```text
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

mask 会统一映射为 `0-6` 类别和 `255 ignore_index`。如果 mask 是 RGB palette，也会按项目调色板映射到训练类别。CBB 模型如果返回 tuple/list/dict，推理脚本会自动取 segmentation logits。

## 一天内出结果的推荐实验

如果 50 epoch 太慢，而 20 epoch 从零训练效果差，推荐使用 30 epoch 作为默认折中：

```text
resnet_unet + ImageNet 预训练 encoder + AMP 混合精度
```

先准备 DA split：

```bash
python scripts/prepare_loveda.py --project_root .
python scripts/prepare_loveda_da.py --project_root .
```

跑 Base U-Net source-only：

```bash
python scripts/train_da_baseline.py --task urban_to_rural --setting source_only --model unet --epochs 30 --batch_size 4 --img_size 512 --amp
python scripts/train_da_baseline.py --task rural_to_urban --setting source_only --model unet --epochs 30 --batch_size 4 --img_size 512 --amp
```

跑改进主模型 ResNet-U-Net source-only：

```bash
python scripts/train_da_baseline.py --task urban_to_rural --setting source_only --model resnet_unet --epochs 30 --batch_size 4 --img_size 512 --amp
python scripts/train_da_baseline.py --task rural_to_urban --setting source_only --model resnet_unet --epochs 30 --batch_size 4 --img_size 512 --amp
```

生成目标域伪标签并跑 self-training：

```bash
python scripts/generate_pseudo_labels.py --task urban_to_rural --model resnet_unet --threshold 0.9 --class_balanced
python scripts/train_da_baseline.py --task urban_to_rural --setting self_training --model resnet_unet --epochs 30 --batch_size 4 --img_size 512 --amp

python scripts/generate_pseudo_labels.py --task rural_to_urban --model resnet_unet --threshold 0.9 --class_balanced
python scripts/train_da_baseline.py --task rural_to_urban --setting self_training --model resnet_unet --epochs 30 --batch_size 4 --img_size 512 --amp
```

时间充足时补 Oracle 上界：

```bash
python scripts/train_da_baseline.py --task urban_to_rural --setting oracle --model unet --epochs 30 --batch_size 4 --img_size 512 --amp
python scripts/train_da_baseline.py --task rural_to_urban --setting oracle --model unet --epochs 30 --batch_size 4 --img_size 512 --amp
python scripts/train_da_baseline.py --task urban_to_rural --setting oracle --model resnet_unet --epochs 30 --batch_size 4 --img_size 512 --amp
python scripts/train_da_baseline.py --task rural_to_urban --setting oracle --model resnet_unet --epochs 30 --batch_size 4 --img_size 512 --amp
```

显存不足时把 `--batch_size 4` 改为 `--batch_size 2`。

## 更完整的模型选项

支持模型：

```text
unet
improved_unet
resnet_unet
resnet50_unet
cbb_resnet_unet
cbb_resnet50_unet
ms_cbb_resnet_unet
ms_cbb_resnet50_unet
segnet
```

## CBB-ResUNet 改进实验

当前 ResNet-U-Net 的主要问题是 Background bias：Barren、Road、Forest、Agriculture 等前景类别容易被误分为 Background。CBB-ResUNet 针对这个问题加入：

```text
ImageNet-pretrained ResNet encoder
轻量 ASPP 多尺度上下文
Attention-gated skip connection
Class-balanced CE + Dice + Focal loss
Boundary auxiliary head
```

单独训练 CBB-ResUNet：

```bash
python scripts/train.py \
  --model cbb_resnet_unet \
  --epochs 50 \
  --batch_size 4 \
  --img_size 512 \
  --amp \
  --loss_type cbb \
  --auto_class_weights \
  --boundary_loss_weight 0.2
```

当前 CBB-ResUNet 已完成 50 epoch 监督训练，记录结果为：

```text
best_epoch: 40
best_mIoU: 0.458527
final_mIoU: 0.443428
final_pixel_acc: 0.628367
final_train_loss: 1.079159
final_val_loss: 1.881339
loss_type: cbb
```

可选的低风险训练控制参数：

```bash
python scripts/train.py \
  --model cbb_resnet_unet \
  --epochs 50 \
  --batch_size 4 \
  --img_size 512 \
  --amp \
  --loss_type cbb \
  --auto_class_weights \
  --class_weight_max 5.0 \
  --boundary_loss_weight 0.2 \
  --boundary_loss_warmup_epochs 5 \
  --ce_weight 1.0 \
  --dice_weight 0.5 \
  --focal_weight 0.5 \
  --early_stop_patience 10
```

快速小测试：

```bash
python scripts/train.py --model cbb_resnet_unet --epochs 1 --batch_size 2 --img_size 256 --num_workers 2 --amp
```

## MS-CBB-ResUNet 多尺度上下文增强实验

当前 CBB-ResUNet 已经缓解了 class imbalance、foreground/background bias 和边界监督问题，但仍然存在：

```text
Barren / Forest / Agriculture / Road -> Background absorption
Barren, Forest, Agriculture 互相混淆
大面积地物、中尺度建筑、细长道路、碎片裸地的尺度差异
边界区域粗糙或断裂
```

新增 `ms_cbb_resnet_unet`，英文全称：

```text
Multi-Scale Context and Class-Balanced Boundary-Aware ResUNet
```

中文名称：

```text
多尺度上下文增强的类别均衡边界感知 ResUNet
```

该模型参考 DeepLabv3+ 的 ASPP 思想，但不是直接复现 DeepLabv3+。它在 CBB-ResUNet 的 ResNet encoder 和 U-Net decoder 之间加入更明确的多尺度上下文模块：

```text
ResNet encoder
-> MultiScaleContextASPP, dilation rates = 1 / 6 / 12 / 18 + image pooling
-> Attention U-Net decoder
-> Segmentation head
-> Context-guided boundary head
```

方法演进逻辑：

```text
U-Net:
基础 encoder-decoder baseline。

ResNet-U-Net:
引入预训练 ResNet backbone，提高语义特征表达能力。

CBB-ResUNet:
加入类别均衡损失和边界辅助监督，缓解 background bias。

MS-CBB-ResUNet:
进一步加入 ASPP 多尺度上下文模块和上下文引导边界头，增强多尺度地物和复杂纹理区域的建模能力。
```

单独训练新模型，不覆盖已有结果：

```bash
python scripts/train.py \
  --model ms_cbb_resnet_unet \
  --epochs 50 \
  --batch_size 4 \
  --img_size 512 \
  --amp \
  --loss_type cbb \
  --auto_class_weights \
  --class_weight_max 4.0 \
  --boundary_loss_weight 0.2 \
  --boundary_loss_warmup_epochs 5 \
  --ce_weight 1.0 \
  --dice_weight 0.5 \
  --focal_weight 0.5 \
  --early_stop_patience 10
```

输出目录：

```text
outputs/ms_cbb_resnet_unet/
```

评估：

```bash
python scripts/evaluate.py --model ms_cbb_resnet_unet --batch_size 4 --img_size 512
```

与已有三模型一起生成科研图和 qualitative visualization：

```bash
python scripts/research_visualization.py \
  --models unet resnet_unet cbb_resnet_unet ms_cbb_resnet_unet \
  --batch_size 4 \
  --img_size 512 \
  --samples_per_domain 4
```

一键运行新模型实验：

```bash
bash scripts/run_ms_cbb_experiment.sh
```

方法说明文档：

```text
docs/ms_cbb_resunet_method.md
```

一键跑 Base U-Net、ResNet-U-Net、CBB-ResUNet 和科研图：

```bash
bash scripts/run_cbb_experiments.sh
```

## CBB-ST / DACS-style 跨域自训练

为了对应 DACS、CBST、IAST 这类顶会/高水平 UDA 思路，项目新增轻量 **CBB-ST**：

```text
1. source-only CBB-ResUNet
2. target-domain class-balanced pseudo labels
3. rare-class threshold for Road/Barren/Agriculture
4. source GT + target pseudo-label ClassMix training
```

单方向 Urban -> Rural：

```bash
python scripts/prepare_loveda.py --project_root .
python scripts/prepare_loveda_da.py --project_root .

python scripts/train_da_baseline.py \
  --task urban_to_rural \
  --setting source_only \
  --model cbb_resnet_unet \
  --epochs 30 \
  --batch_size 4 \
  --img_size 512 \
  --amp \
  --loss_type cbb \
  --auto_class_weights \
  --boundary_loss_weight 0.2

python scripts/generate_pseudo_labels.py \
  --task urban_to_rural \
  --model cbb_resnet_unet \
  --threshold 0.9 \
  --rare_threshold 0.75 \
  --class_balanced

python scripts/train_cbb_st.py \
  --task urban_to_rural \
  --model cbb_resnet_unet \
  --epochs 30 \
  --batch_size 4 \
  --img_size 512 \
  --amp
```

双方向一键运行：

```bash
bash scripts/run_cbb_st_da.sh
```

CBB-ST 输出：

```text
outputs/da/urban_to_rural/cbb_st/cbb_resnet_unet/train_log.csv
outputs/da/urban_to_rural/cbb_st/cbb_resnet_unet/best_miou.pth
outputs/da/rural_to_urban/cbb_st/cbb_resnet_unet/train_log.csv
outputs/da/rural_to_urban/cbb_st/cbb_resnet_unet/best_miou.pth
```

重点查看：

```text
outputs/cbb_resnet_unet/best_miou.pth
outputs/cbb_resnet_unet/best.pth
outputs/cbb_resnet_unet/last.pth
outputs/cbb_resnet_unet/train_log.csv
outputs/ms_cbb_resnet_unet/best_miou.pth
outputs/ms_cbb_resnet_unet/best.pth
outputs/ms_cbb_resnet_unet/last.pth
outputs/ms_cbb_resnet_unet/train_log.csv
outputs/research_figures/domain_metrics.csv
outputs/research_figures/paper_background_bias_focus.png
outputs/research_figures/paper_confusion_matrix_cbb_resnet_unet.png
outputs/research_figures/paper_qualitative_grid.png
```

普通监督训练：

```bash
python scripts/train.py --model resnet_unet --epochs 30 --batch_size 4 --img_size 512 --amp
```

普通监督评估：

```bash
python scripts/evaluate.py --model resnet_unet --batch_size 4 --img_size 512
```

## 结果输出

DA 训练输出：

```text
outputs/da/{task}/{setting}/{model}/best_miou.pth
outputs/da/{task}/{setting}/{model}/last.pth
outputs/da/{task}/{setting}/{model}/train_log.csv
outputs/da/{task}/{setting}/{model}/loss_curve.png
outputs/da/{task}/{setting}/{model}/miou_acc_curve.png
```

其中：

```text
task = urban_to_rural 或 rural_to_urban
setting = source_only, self_training, oracle
model = unet, resnet_unet 等
```

## 论文表格

训练完成后生成 LoveDA 论文 baseline 对比表：

```bash
python scripts/build_loveda_paper_tables.py
```

输出：

```text
outputs/paper_tables/model_comparison.csv
outputs/paper_tables/model_comparison.md
outputs/paper_tables/paper_semantic_segmentation_baselines.csv
outputs/paper_tables/paper_uda_baselines.csv
outputs/paper_tables/ours_da_results.csv
outputs/paper_tables/uda_comparison_table.csv
```

`model_comparison.csv` 会自动读取以下日志，有哪个读取哪个，不存在则跳过：

```text
outputs/unet/train_log.csv
outputs/resnet_unet/train_log.csv
outputs/cbb_resnet_unet/train_log.csv
outputs/ms_cbb_resnet_unet/train_log.csv
```

字段包括：

```text
model, epochs, best_epoch, best_mIoU, final_mIoU, final_pixel_acc, final_train_loss, final_val_loss, loss_type
```

`uda_comparison_table.csv` 会合并：

```text
LoveDA paper reported UDA baselines
our source_only results
our self_training results
our oracle results
```

## 科研风格可视化

对普通监督模型生成论文风格图：

```bash
python scripts/research_visualization.py --models unet resnet_unet cbb_resnet_unet ms_cbb_resnet_unet --batch_size 4 --img_size 512 --samples_per_domain 4
```

输出：

```text
outputs/research_figures/domain_metrics.csv
outputs/research_figures/domain_metrics.json
outputs/research_figures/research_summary.md
outputs/research_figures/paper_scorecard_table.png
outputs/research_figures/paper_training_curves.png
outputs/research_figures/paper_domain_summary.png
outputs/research_figures/paper_per_class_iou.png
outputs/research_figures/paper_domain_class_iou_heatmap.png
outputs/research_figures/paper_background_bias_focus.png
outputs/research_figures/paper_background_absorption_by_class.png
outputs/research_figures/paper_background_absorption.png
outputs/research_figures/paper_summary_radar.png
outputs/research_figures/paper_confusion_matrix_unet.png
outputs/research_figures/paper_confusion_matrix_resnet_unet.png
outputs/research_figures/paper_confusion_matrix_cbb_resnet_unet.png
outputs/research_figures/paper_confusion_matrix_ms_cbb_resnet_unet.png
outputs/research_figures/paper_palette_legend.png
outputs/research_figures/paper_qualitative_grid.png
outputs/research_figures/per_image_quality_scores.csv
outputs/research_figures/per_image_prediction_distribution.csv
outputs/research_figures/selected_good_cases.csv
outputs/research_figures/selected_failure_cases.csv
outputs/research_figures/paper_qualitative_good_cases.png
outputs/research_figures/paper_qualitative_usable_cases.png
outputs/research_figures/paper_qualitative_failure_cases.png
outputs/research_figures/paper_qualitative_water_overprediction_cases.png
outputs/research_figures/qualitative_panels/
```

定性筛选会额外计算 per-image diagnostics：

```text
pixel_acc, mIoU, foreground_mIoU
foreground_ratio
foreground_to_background_error_rate
background_to_foreground_error_rate
GT / Prediction class count
GT / Prediction dominant class ratio
Prediction background ratio
Prediction water ratio
Prediction main class
```

`good cases` 会排除预测类别过度单一、预测 Water/Background 占比过高、预测有效类别少于 2、GT 极端单类等样本。如果严格 good cases 不足，脚本会降级为 `Representative usable qualitative cases`，不会把普通可用样本硬说成 good cases。

评估或科研可视化还会生成：

```text
outputs/paper_tables/per_class_iou.csv
outputs/paper_tables/per_class_iou.md
outputs/paper_tables/background_absorption.csv
```

`background_absorption.csv` 统计每个前景真实类别被预测成 Background 的比例，例如 Building -> Background、Barren -> Background、Forest -> Background、Agriculture -> Background，并按比例从高到低排序。

## 最终报告

生成最终 Markdown 报告：

```bash
python scripts/build_loveda_paper_tables.py
python scripts/research_visualization.py --models unet resnet_unet cbb_resnet_unet ms_cbb_resnet_unet --batch_size 4 --img_size 512 --samples_per_domain 4
python scripts/generate_final_report.py
```

输出：

```text
outputs/final_report/loveda_cbb_experiment_report.md
```

报告包含实验目的、模型结构、CBB loss、模型对比表、CBB best/final 指标、per-class IoU、confusion matrix、background absorption、定性 good/usable cases、failure cases、结论与后续改进方向。

报告写作时应明确：CBB-ResUNet 的主要价值是缓解 background bias 和提升前景类别均衡性，但并没有完全解决 Barren、Forest、Agriculture 的混淆问题。如果严格 good qualitative cases 不足，应诚实标注为 usable cases 或 failure analysis。

预测单张图片：

```bash
python scripts/predict.py --model resnet_unet --image path/to/image.png --img_size 512
```

输出：

```text
原图
预测 mask
彩色分割图
overlay 叠加图
```

## 论文写作逻辑

建议论文主线：

```text
1. LoveDA Urban/Rural domain gap
2. Base U-Net source-only baseline
3. ResNet-U-Net with ImageNet pretrained encoder
4. CBB-ResUNet with class-balanced focal-dice and boundary supervision
5. MS-CBB-ResUNet with ASPP-style multi-scale context and context-guided boundary refinement
6. High-confidence class-balanced pseudo-label self-training
7. Compare with LoveDA paper reported Source only, Oracle, CBST, IAST and other UDA baselines
```

注意：LoveDA 原论文包含 district-level split。当前公开压缩包目录暴露的是 `Urban/Rural` 文件夹，本项目实现的是 domain-folder-level Urban<->Rural 复现。若获得官方 district 元数据，可替换 `outputs/domain_splits/*/*.csv`，训练脚本无需改动。

论文草稿：

```text
docs/loveda_reproduction_paper.md
```
