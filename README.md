# ICCAD 2026 FloorSet Challenge —— 项目说明

> 本文件替代原来的 `workspace/introduction.md`（那份是 AI 生成、有 3 处错误，已弃用）。
> 一切以 `FloorplanningContest_ICCAD_2026_v10.pdf` + `FloorSet/iccad2026contest/` 代码为准。

## 1. 任务

把 `k` 个矩形 block 放到 2D 平面上，输出每块的 `(x, y, w, h)`（左下角 + 宽高）。
没有固定画布：包围盒（bbox）由解自己决定，但要在 bbox 上满足 boundary 约束。
目标是最小化 **HPWL + bbox 面积**，同时满足硬约束、尽量少违反软约束，并且要快。

### 1.1 「固定轮廓」到底取消了没有？（已确认：取消了）

这个点很容易被 PDF 误导，结论如下，证据三条：

1. **PDF 第 3–5 页的 Problem Statement 里没有任何画布尺寸/轮廓约束**。硬约束只有 4 条
   （面积和尺寸、无重叠、fixed 不可变、preplaced 不可变）；`Expected Output` 只要求
   左下角坐标和宽高，从没给过画布大小。PDF 里出现的 "fixed-outline floorplanning"
   是**问题背景/文献术语**，"rectangular blocks with a fixed rectangular outline"
   是**数据集的生成方式**，都不是本竞赛的约束。
2. **仓库 README 的 Constraint Relaxations 表**明确写着：
   `Fixed Outline ✅ Removed — No fixed canvas size; compactness is implicitly optimized
   via bounding box area ...`（和 `Aspect Ratio ✅ Relaxed`、浮点坐标一起列的）。
3. **evaluator 代码里没有任何画布检查**：`calculate_bbox_area()` 从解本身算 bbox，
   boundary 判定用的也是解的 bbox（`x_min_bb … y_max_bb`）。

所以：**轮廓由你的解决定，boundary 是唯一和"边界"有关的东西，而且它是软约束。**
推论：把布局整体平移不影响分数；bbox 越小越好（但低于 baseline 不再加分）。

## 2. 评分

```
Cost = min( (1 + 0.5·(HPWL_gap + Area_gap)) · exp(2·V_rel) · max(0.7, R^0.3),  M-1e-6 )
     = M = 10       若任一硬约束违反（不可行）

Total = Σ_{i=21..120} Cost[i] · e^{n_i/12} / Σ e^{n_j/12}
```

四个必须记住的性质：

1. **gap 从下方 clamp 到 0**（`max(0, ·)`，只在 evaluator 里，PDF 没写）→ 比 baseline 好不加分。
2. **面积项几乎免费**：GT 填充率中位 97.1%，只要零浪费铺砌，`bbox = Σarea < baseline` → area gap ≤ 0。
3. **软约束很贵**：`V_rel = 违约数 / N_soft`，`N_soft` 中位 44.5 → 每违反 1 个 ≈ ×1.046 ≈ 9% 的 gap 等价。
4. **运行时间**：`max(0.7, R^0.3)`，快 3× 到顶（−30%）；本地 evaluator 固定 `R=1.0`。

权重：n=116–120 占 34%，n≥101 占 81% → **大实例决定名次**。

## 3. 约束

| 类型 | 内容 | 判定 |
|---|---|---|
| 硬 | 无重叠 | 交面积 = 0；共边允许；容差 1e-6 |
| 硬 | 面积 | 非 fixed/preplaced 块：`|w·h − a|/a ≤ 1%` |
| 硬 | fixed | `(w,h)` 与输入完全一致（tol 1e-4） |
| 硬 | preplaced | `(x,y,w,h)` 全部一致 |
| 软 | boundary | bitmask 1=左 2=右 4=上 8=下；贴**解自身 bbox** 的边/角；eps 1e-6 |
| 软 | grouping(cluster) | 组内块共享边连成一个连通分量，违反 = `c_p − 1` |
| 软 | MIB | 组内 `(w,h)` 相同，违反 = `s_q − 1`（按 4 位小数比较） |

`N_soft = |boundary| + Σ(|G_p|−1) + Σ(|M_q|−1)`。

## 4. 数据

| 目录 | 内容 | 规模 |
|---|---|---|
| `FloorSet/floorset_lite/` | 训练集（HF 的 FloorSet-Lite） | 100 worker × 90 文件 × 112 = **1,008,000** layout，23.3 GB |
| `FloorSet/LiteTensorDataTest/` | 验证集 | **100** case（`config_21..120`，每档 1 个） |

> 2026-10-29 已整理：删掉了 20 个 worker 的冗余副本；把原来叫 `LiteTensorData/` 的完整训练集
> 改名成 `floorset_lite/`——这正是 `lite_dataset.py` 里 `is_dataset_downloaded()` 期望的名字，
> 所以训练 loader 现在开箱可用（实测 `len(dataset) = 1,008,000`），不会再触发联网重下。

格式：

- 验证集 `inputs = (area[n], b2b[E,3], p2b[E,3], pins[P,2], constraints[n,5])`，
  `labels = (polygons[n,14,2], metrics[8])`；`metrics = [area, n_pins, n_nets, n_b2b, n_p2b, n_hard, b2b_wl, p2b_wl]`。
- 训练集 `inputs[0]` 是 `[n,6]`（面积 + 5 列约束），`labels = (tree[n-1,3], fp[n,4]=(w,h,x,y), metrics[8])`。
- `constraints` 5 列：`fixed, preplaced, mib, cluster, boundary`。

验证集实测统计（100 例）：

- 块数 21–120；`fixed` 1–17 块、`preplaced` 1–9 块、MIB 恰 1 组（3–7 块）、cluster 3–4 组（约 20 块）、boundary 11–37 块
- GT 填充率 95.4%–98.7%（中位 97.1%）；GT 布局 **0/100 是切片结构**
- MIB 组内面积完全相同；fixed 块 `w·h` 精确等于面积目标，宽高比 0.33–3.0
- preplaced 位置任意，锚点 hull 中位占 GT bbox 19.5%（大实例 78–91%）

## 5. 环境

- Python 3.14.5，`torch 2.14.0+cpu`（**无 GPU**），numpy 2.4.6，shapely 2.1.2
- 跑评测（务必在可写目录里跑，结果 JSON 写到 cwd）：
  ```powershell
  cd D:\eda_project\work
  python ..\FloorSet\iccad2026contest\iccad2026_evaluate.py `
      --evaluate ..\FloorSet\iccad2026contest\optimizer_template.py `
      --data-path D:\eda_project\FloorSet -o result.json
  ```
- 注意 `lite_dataset.py` 用 `floorset_lite/worker*` 判断训练集是否已下载（已按此命名）。

## 6. 已测数据（本机）

| 实验 | 结果 |
|---|---|
| 官方模板 `optimizer_template.py` | **100/100 不可行**（全 10.0），hpwl gap 90–180%，中位 11 s |
| 　└ 不可行的直接原因 | 不是重叠（overlaps=0）、也不是面积违规（area_viol=0），而是 **`dimension_violations`**：它的 SA 会 `move_rotate` 任意块，把 fixed 块的宽高转反；而且 B*-tree 从 (0,0) 开始排，preplaced 块的 (x,y) 根本没被钉住 |
| v1 行铺砌（零浪费 + 谱序 + 锚点旁挂） | 100/100 **可行**，total **8.18**；V_rel 0.76（boundary/grouping/MIB 全没做），area gap +0.23~+1.06 |
| 零浪费行铺砌（无约束版，离线测） | area gap 中位 **−2.9%**（够用），hpwl gap 中位 **+34.9%** |
| SP 解码器（Fenwick） | 中位 **0.064 ms**，最大 0.64 ms；无重叠；行铺砌的 SP 可**精确**解回（100/100） |
| 随机 SP（方块） | 密度 0.36，hpwl gap +229% |
| 谱序 SP（方块） | 密度 0.27 |
| 从行铺砌 SP 做一次 swap | 密度 1.00 → 0.72–0.85；形状微调只能救回 0.87 |

**结论**：SP 能表示零浪费布局，但「零浪费」在 SP 空间里是很薄的一层；随机 move 会让面积
立刻变差。所以 SP 的 SA 必须把 area 放进目标函数，并且**初值一定要用行铺砌/切片构造**。

## 7. 路线

| 阶段 | 内容 | 验收 |
|---|---|---|
| 0 | 环境/数据整理、evaluator 跑通 | 100 例表格 |
| 1 | SP 解码器 + 行铺砌初值 + 形状后处理 | 密度 ≥0.97，解码 <0.1 ms |
| 2 | SA（move: 序列 swap/insert、形状、行切分），目标 = 官方 cost | 100/100 可行 |
| 3 | 约束层：preplaced 锚点、boundary 槽位、cluster 合并、MIB 同形 | V_rel ≈ 0 |
| 4 | 训练集大规模自评（GT 当最优基准） | 全尺寸 gap 曲线 |
| 5 | ML warm start（GNN 预测初始序列/顺序） | 同 runtime 下对比 |

## 8. 工具与工作流

```
work/
├─ optimizers/          每个版本一个 solver 文件（v1_rowtiling.py …）
├─ versions/            <id>.json（每个 case 的完整指标）+ index.json
├─ docs/                代码导读（00 结构/版本管理、01 v1、02 v2）
├─ probes/              一次性探索脚本（读数据、量指标）
├─ run_eval.py          跑一个 solver，产出/更新一个版本记录
├─ make_dashboard.py    把所有版本合成 dashboard.html（自包含，双击即可开）
├─ dashboard.html       可视化看板
├─ sp.py                SP 解码器（Fenwick O(n log n)）
└─ CHANGELOG.md         版本表 + 决策记录
```

**想读代码**：从 [`docs/00_项目结构与版本管理.md`](docs/00_项目结构与版本管理.md) 开始，
它讲清目录、git 用法和阅读顺序；然后 `docs/01_v1_详解.md` → `docs/02_v2_详解.md`。

新增一个版本（三步）：

```powershell
cd D:\eda_project\work
python run_eval.py --optimizer optimizers\v2_constraints.py --id v2 --name "constraint-aware" --notes "boundary+cluster+MIB"
python make_dashboard.py
git add -A; git commit -m "v2: ..."; git tag v2
```

看板能回答的问题：

- 每个版本的 **总分 / 可行数 / 平均耗时**，以及随规模变化的 cost 曲线；
- 某个版本里，**HPWL gap × Area gap** 的散点（点大小 = 软约束违反比例）→ 一眼看出该优化哪一项；
- 三类软约束**违约来源**的堆叠比较；
- 任意两个版本**逐 case 的 cost diff**（变好/变差 Top 8）。

## 9. 风险

- **SP + 面积**：如上，SP 拓扑容易浪费 10%+ 面积 → cost +5%。若阶段 2 收不回来，退路是
  换成切片树/行式表示（同一套 SA，只换解码器），并把这个对比写成报告的一节。
- **preplaced**：锚点把坐标系钉死，零浪费铺砌会留下空隙（waste 预算只有 3%）。
- **fixed 块**：宽高固定，会主导所在行/列的高度，可能破坏完美铺砌。
- **运行时间**：2 s 预算 ≈ 3 万次解码（按 0.064 ms），SA 的迭代预算要按这个倒推。
