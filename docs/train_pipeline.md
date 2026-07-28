# 训练流程说明

以下面的命令为例，说明 LingBot-VLA 后训练的完整执行流程：

```bash
bash train.sh tasks/vla/train_lingbotvla.py ./configs/vla/xlerobot_v1.yaml
```

命令分两层：`train.sh` 负责**拉起分布式环境**，`tasks/vla/train_lingbotvla.py` 是**真正的训练主程序**。

## 1. train.sh：启动器

源码很短（`train.sh`），只做三件事：

1. **自动数 GPU**：设置了 `CUDA_VISIBLE_DEVICES` 就按它算，否则用 `nvidia-smi -L` 数出本机全部 GPU 数量。
2. **torchrun 拉起训练进程**：`torchrun --nproc-per-node <GPU数> tasks/vla/train_lingbotvla.py <yaml> ...`，
   每张 GPU 一个进程。多机训练通过 `NNODES` / `NODE_RANK` / `MASTER_ADDR` / `MASTER_PORT`
   环境变量控制，默认单机。
3. **日志落盘**：所有输出 `tee` 到当前目录的 `log.txt`。

## 2. train_lingbotvla.py：训练主流程

按执行顺序（括号内为 `xlerobot_v1.yaml` 配置下的实际效果）：

### 2.1 解析配置、初始化分布式

- 读 yaml 并合并命令行覆盖项（命令行 `--<节>.<参数>` 优先级更高）；
- `dist.init_process_group(nccl)`、设置随机种子；
- rank0 把最终生效的完整配置存为 `output_dir/lingbotvla_cli.yaml`。

### 2.2 构建模型

- 从 `model.model_path`（`robbyant/lingbot-vla-4b`）加载预训练权重；
- `freeze_vision_encoder: false` → 视觉编码器参与训练；
- 配置中没有 `align_params` → **不加载深度模型分支**（深度版需要 `*_depth.yaml` 并提供
  `moge_path` / `morgbd_path`）。

### 2.3 构建数据管线

- 用 `data.data_name`（`xlerobot_v1`）定位 `configs/robot_configs/xlerobot_v1.yaml`，
  构建 `VLADataset`；
- 从 `data.train_path`（`/root/autodl-tmp/aidata/cube_stacking_merged`）读 LeRobot v3.0 数据；
- 按 robot config 做特征映射：12 维原始向量切片重排为 `arm.position`(10) + `effector.position`(2)；
- 加载 `data.norm_stats_file`（`assets/norm_stats/xlerobot_v1.json`）按 `norm_type` 归一化；
- 每个样本 = 当前帧 3 路相机图像 + 当前 state + **未来 50 步动作块**
  （`chunk_size=50`，按数据集 fps 换算时间戳取帧）+ 语言指令（task 文本）。

### 2.4 并行化与优化器

- FSDP2 包装模型（`data_parallel_mode: fsdp2`，`enable_full_shard: false`）；
- `torch.compile` 加速（首个 step 编译较慢属正常）；
- 梯度检查点默认开启；action expert 用 fp32（`enable_fp32: true`）；
- AdamW 优化器，恒定学习率（`lr: 5e-5`, `lr_decay_style: constant`）。

### 2.5 断点恢复

`enable_resume: true` 时，先扫 `output_dir/checkpoints/global_step_*`，找到最新可用的
checkpoint 就恢复**模型、优化器、lr 调度器、dataloader 进度、随机状态**接着训；
没有则从头训。也可用 `load_checkpoint_path` 显式指定。

### 2.6 训练循环

每个 step：

1. 取 `gradient_accumulation_steps` 组 micro-batch，逐组前向 + 反向累积梯度；
   全局批次 = `micro_batch_size × GPU数 × gradient_accumulation_steps`；
2. 损失为 flow-matching（`loss_type` 缺省 `fm` 即 MSE；仿真配置用 `L1_fm`）；
3. 梯度裁剪（`max_grad_norm: 1.0`）→ `optimizer.step()` → `lr_scheduler.step()`；
4. 到达 `max_steps` 即停止。

### 2.7 日志与保存

- 每步把 loss / vla_loss / depth_loss / grad_norm / lr / step_time 写入
  TensorBoard（`output_dir/runs/`）和 `output_dir/checkpoints/loss.jsonl`；
  可选 wandb（`use_wandb: true`）；
- 每 `save_steps` 步保存一个分布式 checkpoint 到 `checkpoints/global_step_N/`；
- rank0 同时导出 HuggingFace 格式权重到 `checkpoints/global_step_N/hf_ckpt/`
  （safetensors + `config.json` + `lingbotvla_cli.yaml`），**该目录即推理/部署直接使用的模型路径**；
- 训练到达 `max_steps` 结束时，若当步没保存过，会自动补存一次。

## 3. 一句话总结

多卡拉起 → 加载 lingbot-vla-4b → 按 robot config 把数据映射到统一特征空间并归一化 →
flow-matching 微调至 `max_steps` → 每 `save_steps` 步产出可直接部署的 HF 权重，支持中断续训。
