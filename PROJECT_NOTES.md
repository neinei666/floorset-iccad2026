# ICCAD 2026 FloorSet —— 现状说明（给组员看的速查）

> 以 `FloorplanningContest_ICCAD_2026_v10.pdf`（PDF）+ `FloorSet/iccad2026contest/`
> 代码为准。`workspace/introduction.md` 大方向可用，只有 3 处需要修正（见下）。

## 1. 三个数据目录到底是什么

| 目录 | 内容 | 结论 |
|---|---|---|
| `FloorSet/LiteTensorData/` | 训练集 **1,008,000** 个 layout（100 workers × 90 文件 × 112） | **完整训练集**，就是 HF 上的 FloorSet-Lite |
| `FloorSet/LiteTensorDataTest/` | 验证集 **100** 个 case（`config_21` … `config_120`，每个 1 个 `litedata_1.pth`） | **验证集本体**，不是"基线的处理数据" |
| `FloorSet/floorset_lite/` | 只有 20 个 worker（`worker_1, 13, 14, …`），4.5 GB | 与 LiteTensorData **逐字节相同**的 20% 子集（MD5 已比对），**冗余，可删** |

`lite_dataset.py` 里判断"训练集是否已下载"用的是 `floorset_lite/worker*` 的数量，
所以现在 `get_training_dataloader()` 会误判未下载并尝试联网重下。要么删掉冗余目录后
把 `floorset_lite` 指向 `LiteTensorData`，要么改这两行路径。

## 2. introduction.md 需要修正的 3 处

1. **`RuntimeFactor^3` 是误读**。PDF 里那个 3 是脚注编号，公式是 `RuntimeFactor^γ`（γ=0.3），
   前后一致，没有笔误。
2. **"只含 hard blocks" 不等于"没有约束"**。按竞赛规则 + evaluator：每例只有 1–17 个
   `fixed`、1–9 个 `preplaced` 的宽高被锁死；**其余块只给面积目标，宽高自由**（只查 `w·h`）。
   同时每例还有 1 个 MIB 组、3–4 个 cluster、11–37 个 boundary 约束。
3. **gap 会从下方 clamp 到 0**（`iccad2026_evaluate.py: quality_factor = 1+α(max(0,hpwl)+max(0,area))`）。
   PDF 没写这一点，但代码写了。战术含义：打得比 baseline 好不加分，**面积项只要 ≤ baseline 就满分**。

## 3. 基线是什么

- 数据里 `metrics[0]` = GT 的 bbox 面积，`metrics[6:8]` = GT 的 b2b / p2b 线长 → 这是
  baseline 的来源（GT 是 optimal-by-construction）。
- 官方 `optimizer_template.py`（B*-tree SA）**不是**有意义的基线：仓库里的
  `optimizer_template_results.json` 显示 **100/100 不可行**（全 10.0），hpwl gap 90–180%。

## 4. 几个实测数字（100 个验证 case）

- GT 填充率（Σblock area / bbox）：95.4% – 98.7%，中位 **97.1%**
- GT 布局 **0/100 是 guillotine（切片）布局**
- `N_soft`：22 – 67，中位 44.5 → **每违反 1 个软约束 ≈ ×1.046 ≈ 9% 的 gap**
- 块数权重：n=116–120 占 34%；n≥101 占 81%

## 5. 下一步（SP 路线）

1. SP 解码器 + 随机 SP 基准：量 **解码耗时** 与 **打包密度**（最关键的未知量）
2. 解码后做"形状后处理"把 bbox 收紧（面积项锁死在 0）
3. SA（目标函数 = 官方 cost，含软约束罚项）
4. 约束层：preplaced 锚点、boundary 槽位、cluster 合并、MIB 同形
5. ML warm start
