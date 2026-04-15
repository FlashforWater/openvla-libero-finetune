# OpenVLA LoRA 微调实验：LIBERO 基准测试

## 项目概述

本项目探索使用 **LoRA 微调 OpenVLA（7B 视觉-语言-动作模型）**，使其适应 LIBERO 仿真基准中的 Franka Panda 机器人。OpenVLA 预训练数据来自 BridgeV2（WidowX 机器人），因此本实验研究的是跨机器人、跨域迁移的挑战与局限性。

**核心发现：**
- 朴素的自回归微调（`labels=input_ids`）导致动作损失被 prompt token 淹没，模型输出几乎不变的动作
- 使用 `ActionTokenizer` 构建正确的 labels（用 `-100` 屏蔽 prompt token），将学习聚焦在动作预测上
- LoRA 微调（仅 0.44% 可训练参数）在大域差距下的跨域迁移效果有限
- 夹爪（gripper）维度展现了显著改善，但位置维度仍欠拟合

## 背景

### 什么是 OpenVLA？

OpenVLA 是一个开源的视觉-语言-动作模型，接收机器人摄像头图像和自然语言指令，直接输出 7 维机器人动作（x, y, z, roll, pitch, yaw, gripper）。架构包括：

- **双视觉编码器**：DinoV2（空间细节）+ SigLIP（语义理解）
- **投射层**：将视觉特征映射到 LLM 嵌入空间
- **LLM 骨干**：Llama 2 7B，自回归生成动作 token
- **动作 token 化**：连续动作离散化为 256 个 bin，映射到 LLM 词汇表末尾的 256 个 token

### 为什么选择 LIBERO？

LIBERO 是机器人学习领域广泛使用的标准化基准（OpenVLA-OFT、π₀ 等论文均在此报告结果）。它使用 Franka Panda 机器人，不在 OpenVLA 的预训练数据中。这个刻意的域差距使我们能够研究：

1. VLA 模型对未见过的机器人的迁移能力
2. LoRA 微调能否弥补这个差距
3. 什么训练策略最有效

## 方法

### 训练策略的迭代演进

本项目经历了三个版本的迭代，每个版本都解决了前一版本中发现的问题。

#### 版本 1：朴素自回归微调

```python
labels = input_ids  # 预测所有 token，包括 prompt
```

**配置：** r=16, target_modules=[q_proj, v_proj], 10 个演示, 3 个 epoch

**发现的问题：** Loss 收敛到 0.36，但模型对所有输入输出几乎相同的动作。原因是 Loss 被 prompt token 的预测主导（模型几个 batch 就学会了），动作学习信号被稀释。

#### 版本 2：增加数据量 + 扩大 LoRA 覆盖范围

**改进：** r=32, target_modules=[q_proj, k_proj, v_proj, o_proj], 50 个演示, 5 个 epoch, 余弦学习率调度

**结果：** Loss 略有改善（0.32）但仍然停滞。根本的训练目标问题未解决——增加数据和 LoRA 覆盖范围有帮助，但无法解决 label 设计问题。

#### 版本 3：ActionTokenizer + 正确的 Label 屏蔽

```python
labels = [-100, -100, ..., -100, action_token_1, ..., action_token_7]
#         prompt 部分（忽略）      动作 token（在此计算损失）
```

**关键洞察：** OpenVLA 的动作 token 不是普通的数字 token，而是占据词汇表末尾特定范围（ID 31744-32000）的特殊 token。官方的 `ActionTokenizer` 正确地将连续动作编码为这些 token ID，并将 prompt 位置用 -100 屏蔽。

**结果：** Loss 稳定在 2.46——数值上比 v1/v2 高，但这纯粹反映了动作预测质量。夹爪预测的多样性显著改善。

### 训练细节

| | v1 | v2 | v3 |
|---|---|---|---|
| 演示数量 | 10（约 980 样本） | 50（约 5068 样本） | 50（约 5068 样本） |
| LoRA rank | 16 | 32 | 32 |
| LoRA 目标层 | q, v | q, k, v, o | q, k, v, o |
| 训练轮数 | 3 | 5 | 5 |
| 学习率调度 | 恒定 | 余弦退火 | 余弦退火 |
| Labels | input_ids | input_ids | 屏蔽（-100） |
| 最终 Loss | 0.36 | 0.32 | 2.46 |
| 可训练参数 | 约 16M（0.22%） | 约 33M（0.44%） | 约 33M（0.44%） |

## 实验结果

### 预测多样性分析

使用未见过的 demo_15 中 5 帧的预测标准差来衡量模型是否对不同图片输出不同动作：

| 维度 | v2 标准差 | v3 标准差 | 变化 |
|---|---|---|---|
| x | 0.000000 | 0.000000 | 无变化 |
| y | 0.015799 | 0.000000 | 下降 |
| z | 0.017045 | 0.015275 | 接近 |
| roll | 0.000000 | 0.002285 | 略有改善 |
| pitch | 0.043139 | 0.002144 | 下降 |
| yaw | 0.084458 | 0.009671 | 下降 |
| gripper | 0.426667 | **0.975954** | **显著改善** |

**关键观察：** v3 模型在夹爪维度上的多样性大幅提升——学会了区分"张开"和"闭合"状态。但位置维度（x, y, z）仍接近恒定，表明模型尚未学到有意义的空间控制能力。

### 效果有限的原因分析

1. **域差距过大：** BridgeV2（真实世界 WidowX）与 LIBERO（仿真 Franka Panda）在视觉外观、摄像头视角、机器人形态上差异显著
2. **动作空间不匹配：** `unnorm_key="bridge_orig"` 使用 BridgeV2 的归一化统计量进行反归一化
3. **LoRA 容量不足：** 仅 0.44% 的可训练参数可能不足以弥补跨机器人的迁移
4. **单任务训练：** 仅使用一个 LIBERO 任务，限制了场景多样性

## 技术深度剖析：动作 Token 机制

OpenVLA 将 LLM 词汇表的**最后 256 个 token**（ID 31744-32000）保留为动作 bin。每个连续动作值经过以下处理：

1. 裁剪到 [-1, 1] 范围
2. 离散化到 256 个均匀 bin 中的一个
3. 映射为 token ID：`token_id = vocab_size - bin_index`

使用 `labels=input_ids` 会在所有 token 上计算损失，包括固定不变的 prompt。正确的做法是用 `-100` 屏蔽 prompt 位置，仅在 7 个动作 token 上计算损失。

## 项目结构

```
openvla-libero-finetune/
├── README.md
├── requirements.txt
├── .gitignore
├── results/                      # 训练/评估输出
└── scripts/
    ├── explore_data.py           # 探索 LIBERO HDF5 数据集结构
    ├── 01_inference_basic.py     # OpenVLA 基础推理 demo
    ├── 02_inference_libero.py    # 在 LIBERO 样本上跑原始 OpenVLA（验证域差距）
    ├── 03_finetune_v1.py         # v1：朴素 LoRA 微调（labels=input_ids）
    ├── 04_finetune_v2.py         # v2：扩大数据量 + LoRA 覆盖范围
    ├── 05_finetune_v3.py         # v3：用 ActionTokenizer + 屏蔽 prompt label
    ├── 06_eval_v3.py             # 评估 v3 LoRA 的预测多样性
    ├── action_tokenizer.py       # OpenVLA 官方 ActionTokenizer（动作离散化）
    └── debug_tokens.py           # 检查模型输出的 token ID 是否落在动作区间
```

**脚本执行顺序**：`explore_data.py` → `01` → `02` → `03/04/05`（任选版本微调）→ `06`（评估）

**路径配置**：脚本使用以下环境变量覆盖默认路径，不设置时默认读写 `~/.cache/huggingface/` 和 `~/openvla-lora-libero-v*`：
- `LIBERO_HDF5`：LIBERO demo HDF5 文件路径
- `OPENVLA_LORA_V1` / `V2` / `V3`：三个版本 LoRA adapter 的保存/加载路径

## 环境搭建

```bash
conda create -n openvla python=3.10 -y
conda activate openvla
pip install -r requirements.txt

# 国内用户设置镜像
export HF_ENDPOINT=https://hf-mirror.com
```

## 经验总结

1. **理解模型内部机制至关重要。** 通过调试实际的 token ID，才发现了动作 token 的特殊编码方式。
2. **训练目标设计比超参数调优更重要。** 修正 labels（v2→v3）带来的改善远大于增加数据量（v1→v2）。
3. **域差距是真实的挑战。** 仅 0.44% 可训练参数的 LoRA 不足以完成大跨度的跨机器人迁移。
4. **迭代实验是常态。** 每个版本都揭示了新的洞察，为下一步改进提供方向。

## 未来工作

- 使用 FSDP 进行全量微调，增加可训练参数容量
- 跨多个 LIBERO 任务套件进行多任务训练
- 在 LIBERO 仿真环境中进行闭环评估
- 使用 OpenVLA 预训练数据中包含的机器人（BridgeV2/WidowX）进行域内评估
- 与 OpenVLA-OFT（动作分块 + 连续动作表示）进行对比

## 参考文献

- [OpenVLA: An Open-Source Vision-Language-Action Model](https://openvla.github.io/) (Kim et al., 2024)
- [RT-1: Robotics Transformer for Real-World Control at Scale](https://arxiv.org/abs/2212.06817) (Brohan et al., 2023)
- [RT-2: Vision-Language-Action Models](https://arxiv.org/abs/2307.15818) (Brohan et al., 2023)
- [LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning](https://arxiv.org/abs/2306.03310) (Liu et al., 2023)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al., 2021)

