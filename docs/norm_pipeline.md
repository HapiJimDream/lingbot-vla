# 归一化统计流程说明

`scripts/compute_norm.py` 的作用：**遍历一遍整个数据集，统计 state / action 各维度的分布
（均值、方差、分位数等），存成 JSON**。训练和推理时 `Normalizer` 用这份文件做归一化/反归一化。

```bash
# 标准跑法（借 torchrun 补齐 RANK/WORLD_SIZE 等环境变量）
CUDA_VISIBLE_DEVICES=0 bash train.sh scripts/compute_norm.py ./configs/vla/xlerobot_v1.yaml

# 或手动补环境变量直接跑
LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 python scripts/compute_norm.py ./configs/vla/xlerobot_v1.yaml
```

> 注意：直接 `python scripts/compute_norm.py` 会在 `TrainingArguments.__post_init__` 崩掉，
> 因为它要读 `LOCAL_RANK` / `RANK` / `WORLD_SIZE` 环境变量（`lingbotvla/utils/arguments.py`）。

## 1. 主要流程

### 1.1 复用训练配置解析

用和训练脚本完全相同的 `Arguments`（model/data/train 三节）解析同一份 yaml。
这是刻意设计：保证 `data_name`（决定 robot config）、`chunk_size`、`norm_stats_file`
与训练时**必然一致**——统计口径不一致训练就废了。

### 1.2 构建数据集，但不加载图像

`VLADataset(..., config=None, do_nomalize=False)`。`do_nomalize=False` 使内部
`load_image=False`——**不解码视频，只读 parquet 里的 state/action**，所以扫全量数据很快。
robot config 的特征映射照常生效：统计的是**切片重排后的目标特征**
（如 `arm.position` 10 维、`effector.position` 2 维），不是原始 key。

### 1.3 确定统计对象

从 `feature_transform` 取：

- state 目标特征名（如 `observation.state.arm.position`）；
- action 目标特征名（如 `action.arm.position`）；
- 每个 action 的 `subtract_state` 标记（`delta_norm`）。

给每个特征建一个 `RunningStats` 流式统计器。

### 1.4 全量遍历、流式累积

用普通 DataLoader（batch 取 `train.micro_batch_size`，worker 取 `data.num_workers`）
跑完整个数据集，每个 batch：

- **state**：全部帧的值展平成 `(N, 维度)` 喂入统计器；
- **action，`subtract_state=False`（绝对位置）**：只取每个样本动作块的**第一步**
  `batch[key][:, 0]`——每帧样本都带未来 50 步动作块，整块统计会让同一动作被重复计数；
- **action，`subtract_state=True`（delta 动作）**：把整个 chunk 展平统计，
  最终得到按 50 步逐步展开的统计（delta 的分布和步长相关）。

`RunningStats.update`（`lingbotvla/utils/normalize.py`）用增量公式维护
running mean / mean-of-squares，外加 min/max 和直方图（用于分位数），
内存占用恒定，不需要把数据全部读进内存。

### 1.5 计算最终统计量并落盘

对每个特征调 `get_statistics()`：由 mean / mean-of-squares 推出 std，
再由直方图算 q01/q99/q02/q98（delta 动作 reshape 成 `(chunk_size, 维度)` 逐步统计）。
最后写到 `data.norm_stats_file`（如 `assets/norm_stats/xlerobot_v1.json`）。

训练时 `Normalizer` 按 `data.norm_type` 取数：

| norm_type | 使用的统计量 |
|-----------|--------------|
| `meanstd`（真机推荐） | mean / std 标准化 |
| `bounds_99`（RoboTwin 仿真推荐） | q01 / q99 分位数缩放 |
| `minmax` | min / max |
| `identity` | 不归一化 |

## 2. 为什么不用数据集自带的 meta/stats.json

LeRobot 数据集的 `meta/stats.json`（以及 `meta/episodes/*.parquet` 的逐 episode 统计）
确实已包含各字段的 min/max/mean/std/q01…q99，但项目不能直接使用，原因有四：

1. **统计对象不同：原始 key vs 重排后的目标特征。**
   `stats.json` 统计的是原始 `observation.state` / `action`（原始维度排布），
   而 `Normalizer` 按 robot config 重排后的目标特征名查表
   （`observation.state.arm.position` 等），key 和维度排布都对不上。
   项目没有"从原始统计切片重排"的转换逻辑，统一在变换后的数据上直接重算。

2. **action 的统计口径可能完全不同。**
   对 `subtract_state: True` 的 delta 动作，需要的是 **action 减去当前 state 后、
   按动作块逐步展开**的分布——这种统计 `stats.json` 里不存在，也无法从中推出。
   框架为对所有配置统一口径，一律重算。

3. **文件 schema 不同。**
   `Normalizer` 读的结构是 `{norm_stats: {特征名: {mean, std, q01, q99, q02, q98, min, max}}}`，
   其中 bounds 类归一化还会用到 q02/q98；`stats.json` 只有 q01/q10/q50/q90/q99，缺字段。

4. **多数据集混训场景。**
   `data.train_path` 支持逗号分隔多个数据集，需要**跨数据集的联合统计**；
   各数据集自带的 `stats.json` 无法直接合并（分位数不可加）。

`stats.json` 本质是 LeRobot 生态服务于其内置 policy 的通用统计；本项目的归一化发生在
**特征映射之后的统一特征空间**，口径和格式都不同，必须用 `compute_norm.py` 在同一套
robot config / chunk_size 下重算。好在它不解码视频、只扫 parquet，速度很快。
