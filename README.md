# ICCAD 2026 FloorSet Challenge —— 项目说明

> 本文件替代原来的 `workspace/introduction.md`（那份是 AI 生成、有 3 处错误，已弃用）。
> 一切以 `FloorplanningContest_ICCAD_2026_v10.pdf` + `FloorSet/iccad2026contest/` 代码为准。

## v9–v14 代码与复现

v9 开始沿用 v8 的网络和序列对，改进候选选择与布局解码。以下成本由官方评估器在 100 个公开验证样例上计算，时间因子为 1，越低越好。各版均有 100 个可行解。

| 版本 | 入口 | 成本 | 主要变化 |
|---|---|---:|---|
| v9c | [v9c_shared.py](optimizers/v9c_shared.py) | 1.480837 | v9a 修复后重选，v9b 按空间顺序排组，v9c 共享同形尺寸 |
| v10b | [v10_rows.py](optimizers/v10_rows.py) | 1.216073 | C++ 行搜索，默认 11,000 步。v10.json 记录早期的 5,000 步实验 |
| v11 | [v11.py](optimizers/v11.py) | 1.145628 | 行端叠放和局部调整 |
| v12 | [v12.py](optimizers/v12.py) | 1.077368 | 行列重排与线性规划 |
| v13 | [v13.py](optimizers/v13.py) | 1.038110 | 多阶段线长与面积优化 |
| v14 | [v14.py](optimizers/v14.py) | 1.030430 | 模块交换与分离轴调整 |
| v14 短时版 | [v14_sprint.py](optimizers/v14_sprint.py) | 1.106614 | 独立的短预算搜索，失败时回退到 v9c |

将本仓库与 [IntelLabs/FloorSet](https://github.com/IntelLabs/FloorSet/tree/62734a5c14fc50c963dfb994a02e6d4a67695aa1) 放在同一父目录下，官方目录命名为 `FloorSet`。以下命令在本仓库根目录执行。v10 及以后需要 C++17 编译器，动态库按本机平台构建。GNN 权重位于 `gnn/ckpt/gnn.pt`。

```bash
python -m pip install -r ../FloorSet/iccad2026contest/requirements.txt scipy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python build_rows.py
python -m unittest test_v9
python verify_v14.py
python run_eval.py --optimizer optimizers/v14.py --id v14_local --name v14
```

`verify_v14.py` 会用官方评估器复核保存的各阶段布局。加上 `--solve` 可以重新求解。要重做 v12 消融实验，先运行 `python verify_v12.py` 生成对照坐标，再运行 `python ablate_v12.py`。脚本默认使用公开验证集，运行时间会随机器和负载变化。

## 0. v1–v8 阶段记录

**技术路线：解析 → 翻译 → 解码**

```
输入 ──▶ ① 解析 ──▶ ② 翻译 ──▶ ③ 解码 ──▶ positions
       质心/相对次序   一致的序列对    合法 + 稠密 + 约束
       (v3–v7)        SP + GNN      行填充（当前瓶颈）
```

| 版本 | 总分 | 可行 | 耗时 | 说明 |
|---|---|---|---|---|
| **v8** | **1.7104** | 100/100 | 35 ms | GNN 预测两两关系 → 重建序列对 → 行填充 |
| oracle SP | 1.759 | 100/100 | 9 ms | 把 GT 的序列对喂给同一个放置层（上界）|
| v7 | 3.446 | 100/100 | 331 ms | 阶段一最好（解析 + LSE + 行/树图，凸包外挂引脚）|
| v0 | 10.000 | 0/100 | 16 s | 官方模板 B*-tree SA |

- **翻译已完成**：从 GT 抽序列对 0 误差、0 成环；GNN 重要对（侧邻/上下）一致率 **0.930**。
- **瓶颈在解码**：hpwl gap 0.368 / area gap 0.143 / V_rel 0.170。
  把 SP 换成 GT 的，分数几乎不变（1.759 vs 1.710）→ SP 误差目前被行填充掩盖。
- 细节与"下一步优先级"见 **[`memory.md`](memory.md)**；
  诊断见 [`docs/09_翻译质量诊断.md`](docs/09_翻译质量诊断.md) 与
  [`docs/10_软块长宽比.md`](docs/10_软块长宽比.md)。

> ⚠️ 本文件第 6 节的数字是阶段一的（当时本地评测口径还没统一）；以 `memory.md` 与
> `versions/index.json` 为准。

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
  cd <仓库根目录>
  python ..\FloorSet\iccad2026contest\iccad2026_evaluate.py `
      --evaluate ..\FloorSet\iccad2026contest\optimizer_template.py `
      --data-path ..\FloorSet -o result.json
  ```
- 注意 `lite_dataset.py` 用 `floorset_lite/worker*` 判断训练集是否已下载（已按此命名）。

### 5.1 目录约定（给协作者）

代码里**没有任何绝对路径**，全部由 `__file__` 反推。要求只有一条：

```
<项目根>/                      ← 随便叫什么
├─ FloorSet/                  ← 官方仓库，必须与本仓库平级（不纳入本仓库）
│  ├─ iccad2026contest/       ← 官方 evaluator / loader
│  ├─ floorset_lite/          ← 训练集（~1M 布局，很大，按需下载）
│  ├─ LiteTensorDataTest/     ← 100 个验证 case（config_21..120）
│  ├─ lite_dataset.py 等
└─ work/                      ← ★ 本仓库
   ├─ paths? 不需要：`gnn/common.py` 里的 WORK/ROOT 就是这么算的
   └─ ...
```

落地步骤：

```powershell
# 1) 把官方 FloorSet 仓库放在本仓库的**同级**目录
git clone https://github.com/IntelLabs/FloorSet.git        # 或直接解压
# 2) 本仓库
git clone git@github.com:neinei666/floorset-iccad2026.git work
# 3) 装依赖
pip install torch numpy shapely
# 4) 验证（应输出 total 1.7104，100/100 可行）
cd work
python run_eval.py --optimizer optimizers/v8_gnn.py --id v8 --name check
```

- **不需要 GPU**：模型只有 444k 参数，CPU 推理 35 ms/case。
- **不需要重新训练**：`gnn/ckpt/gnn.pt`（1.7 MB）已入库。
- 训练数据（`gnn/data/`，2 GB）没入库；要复现训练见 `memory.md §7`。
- 数据下载由官方 loader 自动触发（首次运行会从 HuggingFace 拉，注意体积）。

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

三步主线 **解析 → 翻译 → 解码**，实际执行情况：

| 步 | 内容 | 状态 | 验收 |
|---|---|---|---|
| ① 解析 | 二次规划/LSE 求参考质心；SP 解码器（Fenwick 0.064 ms） | ✅ 已充分探索 | 谱序行铺砌 8.30 → 解析行铺砌 3.90 → LSE 3.45 |
| ② 翻译 | GT 抽序列对 → 4 类成对标签 → 关系 GNN → Borda + 边界修复重建 SP | ✅ 完成 | 抽取 0 误差；重要对一致率 **0.930**；`docs/08` |
| ③ 解码 | SP → 合法布局：切行 + 行高解到铺满 + 引脚原地避让 + boundary/cluster/MIB | ⏳ **当前瓶颈** | v8 **1.7104**，100/100 可行，35 ms |

**下一步（按性价比，详见 `memory.md §5`）**

1. **对"行结构"做局部搜索**（块怎么分行 + 行内顺序 + 行宽），行填充当评价器（~1 ms/次）
   → 预期 hpwl 0.37→0.20、V 0.17→0.13 ⇒ ≈1.52
2. **SP + 形状联合局部搜索**（解码 + 边界项 + 重启跳出形状高原）⇒ ≈1.30
3. 换 kd-tree / 切片式表示（一次性拿到形状自由度 + 稠密填充，但要重写放置层）

**已排除的方向**：为形状另做 ML（优化 > 预测，实测 2.498 vs 2.906）；
先用凸包外挂预放置块（area gap 0.47）；GT 是 slicing 的假设（实测 0/30 可切分）。

## 8. 工具与工作流

```
work/
├─ memory.md             ★ 三步路线的技术状态（接手先读这个）
├─ gnn/                  ★ 阶段二：标签/特征/模型/训练/推理/放置
│  ├─ labels.py          GT 布局 → 一致序列对 → 4 类成对标签 + 权重
│  ├─ features.py        21 维节点特征 + b2b 边 + kNN 边
│  ├─ model.py           纯 PyTorch 消息传递 + 成对头（444k 参数）
│  ├─ build_dataset.py   从 floorset_lite 采 26000 个样本
│  ├─ train.py           加权交叉熵训练
│  ├─ spbuild.py         锦标赛→全序、边界修复、仿射对锚
│  ├─ place.py           ★ 行填充合法化（boundary/cluster/MIB/引脚都在这）
│  ├─ infer.py           端到端推理 + 官方评测
│  ├─ probe_*.py         诊断脚本（翻译质量/边界/面积/形状/精度敏感性）
│  └─ data/ ckpt/        （data/ 有 2 GB，已 gitignore；ckpt/gnn.pt 1.7 MB 入库）
├─ optimizers/          每个版本一个 solver 文件（v1 … v8_gnn.py）
├─ versions/            <id>.json（每个 case 的完整指标）+ index.json
├─ docs/                代码导读（00–07 阶段一、08 阶段二实现、09 翻译质量、10 形状自由度）
├─ probes/              阶段一的一次性探索脚本
├─ run_eval.py          跑一个 solver，产出/更新一个版本记录
├─ make_dashboard.py    把所有版本合成 dashboard.html（自包含，含评分公式说明）
├─ dashboard.html       可视化看板
├─ sp.py                SP 解码器（Fenwick O(n log n)）
└─ CHANGELOG.md         版本表 + 决策记录
```

**想读代码**：先看 [`memory.md`](memory.md)（一页拿到全部结论），
再从 [`docs/00_项目结构与版本管理.md`](docs/00_项目结构与版本管理.md) 入门；
阶段二的核心是 `gnn/place.py` 和 `gnn/spbuild.py`。

新增一个版本（三步）：

```powershell
cd <仓库根目录>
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
