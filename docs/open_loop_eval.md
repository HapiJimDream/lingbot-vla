# 开环评估(Open Loop Evaluation)参数说明

脚本位置:`scripts/open_loop_eval.py`

开环评估在离线数据集上回放轨迹:每隔 `use_length` 步取一帧观测送入模型推理,将预测的动作块(action chunk)与数据集中的真实动作(ground truth)对比,计算 MSE / MAE 并绘制各动作维度的对比曲线图。

## 用法示例

```bash
python scripts/open_loop_eval.py \
    --model_path /path/to/checkpoints/global_step_350/hf_ckpt \
    --data_path /path/to/lerobot_dataset \
    --norm_path assets/norm_stats/xlerobot_v1.json \
    --traj_ids 0 1 2 \
    --use_length 50 \
    --num_denoising_step 10 \
    --save_plot_path ./open_loop_results/
```

## 参数列表

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--model_path` | str | **是** | 无 | 模型 checkpoint 目录的**本地路径**。必须指向包含 `config.json` 和 `lingbotvla_cli.yaml` 的目录(训练产物中通常是 `global_step_xxx/hf_ckpt/` 子目录,而不是 `global_step_xxx/` 本身)。若路径不存在,lerobot 会把它当作 HuggingFace Hub 的 repo id 去下载,并报 `HFValidationError`。 |
| `--robo_name` | str | 否 | `None` | 机器人/数据配置名。缺省时从 checkpoint 内训练配置的 `data_name` 读取,一般无需手动指定。 |
| `--norm_path` | str | 否 | `None` | 训练数据归一化统计文件(norm stats JSON)的路径,用于反归一化动作。缺省时使用模型内置的归一化配置;若评估数据与训练时统计不一致,需显式指定。 |
| `--data_path` | str | 否 | `None` | 验证数据集路径(LeRobot 格式)。可以是本地绝对路径(目录需存在),也可以是 HuggingFace repo id。缺省时使用 checkpoint 训练配置中记录的 `train_path`。 |
| `--traj_ids` | int(可多个) | 否 | `[0]` | 要评估的轨迹(episode)编号,空格分隔,如 `--traj_ids 0 1 2`。超出数据集范围的 id 会被跳过并告警。 |
| `--use_length` | int | 否 | `50` | 每次推理后实际使用的动作块长度(action horizon),同时决定回放时的推理间隔。不能超过模型的 `chunk_size`。 |
| `--num_denoising_step` | int | 否 | `10` | flow-matching / 扩散去噪的迭代步数。步数越多动作越平滑精确,但推理越慢。 |
| `--use_compile` | flag | 否 | 关闭 | 开关参数(无取值)。加上后启用 `torch.compile` 加速推理,首次推理会有编译开销。 |
| `--save_plot_path` | str | 否 | `./open_loop_test/` | 结果图片保存目录,每条轨迹生成 `<traj_id>.png`(真实动作 vs 预测动作曲线,红点为每次推理起点)。目录不存在会自动创建。 |

## 输出

- 终端打印每条轨迹的 MSE / MAE,以及所有轨迹的平均 MSE / MAE(均为反归一化后的动作误差)。
- `--save_plot_path` 目录下每条轨迹一张对比图:各动作维度上 ground truth、预测动作及(维度一致时)状态关节角的曲线。

## 注意事项

1. 每条轨迹最多执行 `max_infer_time=10` 次推理(代码内固定),即最多评估 `10 × use_length` 步。
2. 基座模型路径可通过环境变量 `QWEN25_PATH` 指定,缺省为 `Qwen/Qwen2.5-VL-3B-Instruct`(缺省值会从 HuggingFace 下载,离线环境需设置为本地路径)。
3. 评估固定以 bfloat16 精度运行。
