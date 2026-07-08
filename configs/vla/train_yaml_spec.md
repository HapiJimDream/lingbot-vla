# 训练配置 YAML 参数详解

本文档以 [`real_load20000h.yaml`](real_load20000h.yaml)（真机后训练推荐配置）为例，
逐项解释训练配置的每个参数。参数定义与默认值来源于
`lingbotvla/utils/arguments.py` 中的 `ModelArguments` / `DataArguments` / `TrainingArguments`。

配置分三节：`model:`、`data:`、`train:`，分别对应上述三个 dataclass。
所有参数都可以在命令行用 `--<节>.<参数名> <值>` 覆盖 yaml 中的值（命令行优先级更高），例如：

```bash
bash train.sh tasks/vla/train_lingbotvla.py ./configs/vla/real_load20000h.yaml \
    --data.train_path /path/to/dataset --train.output_dir output/
```

## 1. model 节

```yaml
model:
  model_path: robbyant/lingbot-vla-4b
  tokenizer_path: Qwen/Qwen2.5-VL-3B-Instruct
```

| 参数 | 示例值 | 说明 |
|------|--------|------|
| `model_path` | `robbyant/lingbot-vla-4b` | 预训练 LingBot-VLA 权重路径（HuggingFace repo id 或本地目录）。不填则随机初始化，此时必须给 `config_path`。 |
| `tokenizer_path` | `Qwen/Qwen2.5-VL-3B-Instruct` | 文本 tokenizer 路径。缺省时回退到 `config_path`（进而回退到 `model_path`）。 |

其他可选参数（默认即可，一般不用改）：`config_path`（模型结构配置路径，缺省用
`model_path`）、`attn_implementation`（注意力实现，默认 `flash_attention_2`）、
`moge_path` / `morgbd_path`（深度版模型的 MoGe / LingBot-Depth 权重路径，仅
`*_depth.yaml` 需要）。

## 2. data 节

```yaml
data:
  datasets_type: vla
  data_name: robot_config_filename
  train_path: path_to_dataset
  joints:
    - arm.position: 14
    - effector.position: 2
  cameras:
    - camera_top
    - camera_wrist_left
    - camera_wrist_right
  num_workers: 8
  norm_type: meanstd
  norm_stats_file: norm_path
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `datasets_type` | `mapping` | 数据集类型，VLA 训练固定填 `vla`。 |
| `data_name` | — | **机器人配置文件名**（不含 `.yaml`）。代码按 `robot_config_root/<data_name>.yaml` 加载特征映射，必须与计算归一化统计时一致。 |
| `train_path` | — | 训练数据目录（LeRobot v3.0 格式，即包含 `data/`、`meta/`、`videos/` 的目录），作为 `repo_id` 传给 LeRobotDataset。多个数据集用逗号分隔。 |
| `joints` | `None` | 统一特征空间中各关节组的名称和维度，**顺序即拼接顺序**。每一项 `xxx: N` 对应 robot config 里的 `observation.state.xxx` / `action.xxx`，N 必须等于 robot config 切片拼接后的维度。 |
| `cameras` | `None` | 使用的相机名列表（顺序即输入顺序），对应 robot config 里的 `observation.images.<名字>`。 |
| `num_workers` | `8` | DataLoader 的工作进程数。视频解码较重，CPU 核多可适当调大。 |
| `norm_type` | `bounds_99` | state/action 归一化方式：`meanstd`（均值方差，**真机推荐**）、`bounds_99`（1%~99% 分位数缩放，**RoboTwin 仿真推荐**）、`minmax`、`identity`（不归一化）。 |
| `norm_stats_file` | `None` | 归一化统计 JSON 文件路径，由 `scripts/compute_norm.py` 生成；计算与训练必须用同一路径、同一 `data_name`。 |
| `robot_config_root` | `configs/robot_configs` | 机器人配置的根目录，一般不改。 |
| `img_size` | `224` | 图像输入尺寸。 |
| `prefetch_factor` / `pin_memory` / `drop_last` | `4` / `true` / `true` | DataLoader 常规参数：每 worker 预取批次数 / 锁页内存 / 丢弃最后不完整批次。 |

## 3. train 节

```yaml
train:
  output_dir: "output/"
  data_parallel_mode: fsdp2
  enable_full_shard: false
  module_fsdp_enable: true
  use_compile: true
  rmpad: false
  rmpad_with_pos_ids: false
  ulysses_parallel_size: 1
  freeze_vision_encoder: false
  tokenizer_max_length: 72
  max_action_dim: 75
  max_state_dim: 75
  lr: 5.0e-5
  lr_decay_style: constant
  micro_batch_size: 32
  gradient_accumulation_steps: 1
  max_steps: 40000
  ckpt_manager: dcp
  save_steps: 10000
  save_epochs: 0
  enable_fp32: true
  enable_resume: true
```

### 3.1 输出与断点

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `output_dir` | — | 输出根目录。checkpoint 存到 `output_dir/checkpoints/`，最终 HuggingFace 格式权重在 `checkpoints/*/hf_ckpt`。 |
| `ckpt_manager` | `dcp` | checkpoint 后端：`dcp`（PyTorch Distributed Checkpoint）或 `bytecheckpoint`。 |
| `save_steps` | `0` | 每多少步保存一次 checkpoint，`0` 表示不按步数保存。到达 `max_steps` 结束时总会自动保存一次。 |
| `save_epochs` | `1` | 每多少个 epoch 保存一次，`0` 表示关闭按 epoch 保存（小数据集 epoch 很短时建议关闭，否则 checkpoint 过多）。 |
| `enable_resume` | `false` | 训练中断后重跑同一命令时，自动从 `output_dir` 中最新的 checkpoint 恢复（包括 dataloader 进度）。 |
| `save_hf_weights` | `true` | 最后一个 checkpoint 目录额外导出 HuggingFace 格式权重，供推理/部署使用。 |

### 3.2 批次大小与训练时长

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `micro_batch_size` | `1` | 每张 GPU 单次前向的样本数，直接决定显存占用。 |
| `gradient_accumulation_steps` | `1` | 梯度累积步数。**全局批次 = micro_batch_size × GPU 数 × gradient_accumulation_steps**。显存不够时减小 micro_batch_size、增大此值，保持全局批次不变（参考配置的全局批次为 256）。 |
| `global_batch_size` | `None` | 一般不填，自动按上式计算；若显式填写且与计算值不一致会报错（用作一致性校验）。 |
| `max_steps` | `None` | 最大更新步数，到达即停止（并保存 checkpoint）。 |
| `num_train_epochs` | `None` | 最大训练 epoch 数。与 `max_steps` 至少填一个；两者都填时先到者生效。 |
| `lr` | `5e-5` | 学习率。真机数据推荐 `5e-5`，RoboTwin 仿真配置用 `1e-4`。 |
| `lr_decay_style` | `constant` | 学习率调度器：`constant` 表示恒定学习率。 |
| `lr_warmup_ratio` | `0` | warmup 步数占总步数比例，`0` 表示不做 warmup。 |
| `weight_decay` | `0` | L2 正则强度。 |
| `max_grad_norm` | `1.0` | 梯度裁剪阈值。 |
| `seed` | `42` | 随机种子。 |

### 3.3 并行与显存

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `data_parallel_mode` | `ddp` | 数据并行策略：`ddp` / `fsdp1` / `fsdp2`。推荐 `fsdp2`。 |
| `enable_full_shard` | `true` | FSDP 是否全量分片参数（ZeRO-3）。配置中设为 `false`（相当于 ZeRO-2 风格，通信更少、显存占用更高）；显存吃紧可改 `true`。 |
| `module_fsdp_enable` | `true` | 对模型子模块启用 FSDP 包装。 |
| `use_compile` | `false` | 启用 `torch.compile()` 加速（首个 step 编译较慢属正常现象）。 |
| `ulysses_parallel_size` | `1` | Ulysses 序列并行度，VLA 序列不长，保持 `1`。 |
| `enable_gradient_checkpointing` | `true` | 激活重计算，省显存、略降速度。 |
| `enable_mixed_precision` | `true` | bf16 混合精度训练。 |
| `enable_fp32` | `false` | **action expert（动作头）使用 float32 精度**，提升动作回归数值稳定性，推荐 `true`。 |
| `rmpad` / `rmpad_with_pos_ids` | `true` / `false` | padding-free 训练（去 padding 变长打包）。VLA 训练固定 batch 形状，两者都填 `false`；二者不能同时为 `true`。 |
| `enable_fsdp_offload` / `enable_activation_offload` | `false` | 参数/激活 CPU offload，极端显存受限时才考虑（offload 与梯度累积不兼容）。 |

### 3.4 模型输入与动作空间

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `tokenizer_max_length` | `48` | 语言指令 token 最大长度（配置中为 72），过长会截断。 |
| `max_state_dim` | `32` | state 向量 padding 后的固定维度（配置中为 75）。**实际 state 维度（joints 各项之和）必须 ≤ 此值**；预训练权重按 75 训练，后训练保持 75 不变，不足处自动补零。 |
| `max_action_dim` | `32` | 同上，action 的 padding 维度（配置中为 75）。 |
| `chunk_size` | `50` | 动作块长度：每次预测未来 50 步动作序列。须与归一化统计计算时一致。 |
| `freeze_vision_encoder` | `false` | 是否冻结 VLA 的视觉编码器。数据量小、过拟合明显时可设 `true`。 |
| `train_expert_only` | `false` | 只训练 action expert、冻结整个 VLM。 |
| `loss_type` | `fm` | 损失函数：`fm`（MSE flow-matching，**真机推荐，即缺省不填**）、`L1_fm`（L1 flow-matching，**RoboTwin 仿真推荐**）。 |
| `num_steps` | `10` | 推理时 flow-matching 去噪步数。 |
| `resize_imgs_with_padding` | `[224, 224]` | 视觉输入 resize（带 padding 保持长宽比）后的尺寸。 |

### 3.5 日志与调试（可选）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `use_wandb` / `wandb_project` / `wandb_name` | `false` / `LingBotVLA` / `None` | Weights & Biases 实验记录。 |
| `enable_profiling` 及 `profile_*` | `false` | torch profiler 性能分析。 |
| `empty_cache_steps` | `500` | 每多少步执行一次 `torch.cuda.empty_cache()`。 |

### 3.6 深度注入（仅 LingBot-VLA w/ Depth，`*_depth.yaml`）

`align_params` 配置深度对齐模块（VACO），非深度版模型不需要。字段含义见
[`Training_Config.md`](Training_Config.md) 中的示例：`mode`、`num_task_tokens`、
`use_contrastive`、`contrastive_loss_weight`、`depth_loss_weight`，以及
`depth.moge_path` / `depth.morgbd_path` 两个深度模型权重路径。

## 4. 真机 vs 仿真的关键差异

| | 真机（real_load20000h.yaml） | RoboTwin 2.0（robotwin_load20000h.yaml） |
|---|---|---|
| `norm_type` | `meanstd` | `bounds_99` |
| `loss_type` | 缺省（`fm`，MSE flow-matching） | `L1_fm` |
| `lr` | `5.0e-5` | `1.0e-4` |
