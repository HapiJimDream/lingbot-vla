# Robot Config YAML 配置规范

本文档说明 `configs/robot_configs/*.yaml`（机器人配置文件）的作用、配置原则和各字段含义。

## 1. 作用

不同机器人/数据集的 LeRobot 数据里，state、action、相机的 key 名称和维度排布各不相同。
Robot Config 的作用是把**数据集原始字段**（记录在数据集 `meta/info.json` 的 `features` 里）映射到
**项目统一的特征空间**，训练代码只认统一特征名。

解析入口：`lingbotvla/data/vla_data/utils.py` 中的 `FeatureTransform`。
文件名约定：`configs/robot_configs/<data_name>.yaml`，其中 `<data_name>` 就是训练配置里
`data.data_name` 的值（见 `base_dataset.py`：`robot_config = os.path.join(robot_config_root, f'{data_name}.yaml')`）。

## 2. 配置原则

1. **左边的目标特征名是固定约定，必须与训练配置对齐。**
   训练配置（`configs/vla/*.yaml`）的 `data.joints` 里每一项 `xxx: N` 对应两个目标特征：
   `observation.state.xxx`（N 维）和 `action.xxx`（N 维）；`data.cameras` 里每一项 `yyy`
   对应目标特征 `observation.images.yyy`。加载时会做校验（`check_robot_config`），
   robot config 里出现了训练配置未声明的特征名会直接报错。

2. **右边的 `origin_keys` 写数据集的真实字段名和切片区间，多段切片按书写顺序拼接。**
   项目约定把所有手臂关节拼成 `arm.position`、所有末端执行器（夹爪）拼成
   `effector.position`。双臂数据的原始向量通常是"左臂关节+左夹爪+右臂关节+右夹爪"
   交错排布，所以需要多段切片跳过夹爪位再拼接。拼接后的总维度必须等于训练配置
   `joints` 里声明的维度。

3. **归一化统计与 robot config 绑定。**
   `scripts/compute_norm.py` 使用同一份 robot config 计算统计量，训练时按目标特征名查表。
   因此改动 robot config（切片、顺序、维度）后必须重新计算 `norm_stats_file`，
   且计算时的 `data.data_name` / `data.norm_stats_file` 必须与训练时一致。

## 3. 字段详解

顶层三个 section：`states`、`actions`、`images`，每个都是列表，列表元素是
`目标特征名: {配置}` 的单键字典。

### 3.1 states / actions

```yaml
states:
  - observation.state.arm.position:      # 目标特征名（与训练配置 joints 对应）
      origin_keys:                       # 原始字段切片列表，按顺序拼接
        - observation.state:             # 数据集里的原始 key
            start: 0                     # 切片起点（含）
            end: 5                       # 切片终点（不含）
        - observation.state:             # 同一原始 key 可出现多次，取不同区间
            start: 6
            end: 11
```

`actions` 额外支持两个开关：

| 字段 | 默认值 | 含义 |
|------|--------|------|
| `subtract_state` | `False` | 为 `True` 时，action 按"相对当前 state 的增量（delta）"处理（归一化统计也按 delta 计算）。数据里 action 是**绝对关节位置**时必须填 `False`。注意：`effector.position` / `end.position` 强制要求为 `False`（代码里有 assert）。 |
| `convert_from_state` | `False` | 为 `True` 时，该 action 特征不从数据集的 action 字段读取，而是由对应的 state 序列构造（用于数据集没有单独 action 字段的场景）。 |

补充规则：

- `origin_keys` 也可以是**单个字符串**（不切片，整段改名），如
  `origin_keys: observation.state`。
- 列表元素也可以直接写一个**字符串**（不是字典），表示该字段名在数据集里
  已经是目标名，原样保留、不做映射。
- 切片拼接顺序 = yaml 中的书写顺序，决定了模型输入向量中各关节的排布，
  训练与部署必须使用同一份配置，否则维度错位。

### 3.2 images

```yaml
images:
  - observation.images.camera_top:            # 目标相机名（与训练配置 cameras 对应）
      origin_keys: observation.images.left_head   # 数据集里的原始视频 key，字符串，直接改名
```

图像只做 key 改名，不做切片。相机数量可以少于 3 个，但训练配置的 `cameras`
列表要与这里的 `images` 数量、名称一一对应。

## 4. 示例

### 4.1 RoboTwin（双臂 aloha 式，14 维：每臂 6 关节 + 1 夹爪）

见 `robotwin.yaml`：`arm.position` 取 `[0:6]+[7:13]` 共 12 维，
`effector.position` 取 `[6:7]+[13:14]` 共 2 维。

### 4.2 双臂 SO-101（`xlerobot_v1.yaml`，12 维：每臂 5 关节 + 1 夹爪）

对应数据集 `meta/info.json` 中 `observation.state` / `action` 的 names 顺序为：

```
0-4:  left_shoulder_pan / left_shoulder_lift / left_elbow_flex / left_wrist_flex / left_wrist_roll
5:    left_gripper
6-10: right_* 同上
11:   right_gripper
```

因此切片为：

```yaml
states:
  - observation.state.arm.position:        # 左臂5维 + 右臂5维 = 10维
      origin_keys:
        - observation.state: {start: 0, end: 5}
        - observation.state: {start: 6, end: 11}
  - observation.state.effector.position:   # 左夹爪 + 右夹爪 = 2维
      origin_keys:
        - observation.state: {start: 5, end: 6}
        - observation.state: {start: 11, end: 12}

actions:                                   # action 与 state 排布相同，绝对位置
  - action.arm.position:
      origin_keys:
        - action: {start: 0, end: 5}
        - action: {start: 6, end: 11}
      subtract_state: False
  - action.effector.position:
      origin_keys:
        - action: {start: 5, end: 6}
        - action: {start: 11, end: 12}
      subtract_state: False

images:
  - observation.images.camera_top:
      origin_keys: observation.images.left_head
  - observation.images.camera_wrist_left:
      origin_keys: observation.images.left_left
  - observation.images.camera_wrist_right:
      origin_keys: observation.images.right_right
```

对应的训练配置需要声明 `joints: [arm.position: 10, effector.position: 2]`。

## 5. 适配新数据集的步骤

1. 查看数据集 `meta/info.json` 的 `features`：确认 `observation.state` / `action`
   的 `shape` 和 `names` 顺序，以及所有 `observation.images.*` 的 key。
2. 按第 3 节规则编写 `configs/robot_configs/<data_name>.yaml`。
3. 修改/新建训练配置：`data.data_name = <data_name>`，`data.joints` / `data.cameras`
   与 robot config 的目标特征对齐，`data.train_path` 指向数据集目录。
4. 用 `scripts/compute_norm.py` 重新计算归一化统计，写入 `data.norm_stats_file`
   指定的路径（`data_name`、`norm_stats_file` 必须与训练时一致）。
