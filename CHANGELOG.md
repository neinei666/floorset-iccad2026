# 版本记录

每个版本 = 一次 `run_eval.py` 跑完 100 个验证 case 的结果（`versions/<id>.json`）。
代码版本用本地 git 管理，`git tag vN` 与这里的 id 对应。

| id | 日期 | 方案 | 总分 | 可行 | 说明 |
|---|---|---|---|---|---|
| v0 | 2026-10-29 | 官方 B*-tree SA 模板 | 10.000 | 0/100 | 仓库自带，忽略 fixed/preplaced，全部不可行 |
| v1 | 2026-10-29 | 行铺砌 + 谱序 + 预放置锚点旁挂 | 6.171 | 100/100 | 零浪费行铺砌；fixed/preplaced 精确；boundary/cluster/MIB 未处理 |
| v2 | 2026-10-29 | v1 + 约束感知排列（MIB/簇/边界行） | 5.832 | 100/100 | V_rel 0.76→~0.35，但大实例上预放置 hull 把面积顶爆，靠密度回退兜底 |

## v2 复盘：为什么只涨了一点

- **做成的**：MIB 组统一 `(w,h)`（组内面积相同 → 零违反）；簇成员放进同一行相邻位置（连通）；
  需要底/顶边的块放进首/末行，需要左右边的块放到行两端；fixed/preplaced 全程不动。
- **V_rel 从 0.76 降到 ~0.35**，说明排序策略有效，但**边界只能满足 3 个面**：贴 preplaced
  hull 的那一侧永远够不到 bbox 边（hull 决定那一侧的极值）。
- **面积反而变差**：约束感知的行排列让行高被 fixed 块钳住、行填不满 W，面积在某些大实例上
  翻几倍（case 80 area gap +4.4），总分被拖垮。加"密度回退"（约束版比朴素版大 15% 就退回）
  才勉强压到 5.83。
- **结论**：靠"构造 + 排序"到这里就到头了。要继续降分，必须让布局真正**在 preplaced 块之间
  织进去**（或反过来，用 SA 在行结构上直接以官方 cost 为目标搜索），而不是继续调启发式。

## 关键结论（决定下一步做什么）

1. **可行性是第一道闸**：v0 全不可行 → 10.0；v1 只要可行就立刻降到 6.17。
2. **v1 的两个主要失分项**（看 dashboard 散点/违约图）：
   - `V_rel` 0.6–0.9 → `exp(2V)` ≈ 3–6 倍惩罚（boundary 25%、cluster 20 块完全没做）
   - `area_gap` +0.23…+1.06 → 预放置锚点 hull 太大，铺砌区只能挂在旁边
3. 所以 v2 的目标很明确：**先把 V_rel 打到 0.1 以下**（boundary 槽位 + cluster 合并 + MIB 同形），
   再动 HPWL 和面积。

## 方案演进（决策记录）

- **2026-10-29** 放弃 `workspace/introduction.md`（AI 生成、3 处错误），改以 PDF + evaluator 为准。
- **2026-10-29** **确认「固定轮廓」已被取消**。三条证据：① PDF 的 Problem Statement 里 4 条硬约束
  没有画布约束、Expected Output 也没给画布尺寸；② 仓库 README 的 Constraint Relaxations 表写着
  `Fixed Outline ✅ Removed`；③ evaluator 里 `calculate_bbox_area()` 从解本身算 bbox，boundary
  也以解的 bbox 为参照。PDF 里的 "fixed-outline" 只是问题背景/数据集生成方式。
- **2026-10-29** 数据整理：删掉 20 worker 的冗余副本（与完整集逐字节相同）；把 `LiteTensorData/`
  改名为 `floorset_lite/`（官方 `is_dataset_downloaded()` 期望的名字），训练 loader 实测 1,008,000 条。
- **2026-10-29** SP 解码器实测：Fenwick O(n log n)，中位 0.064 ms；行铺砌的 SP 可精确解回（100/100）。
  随机 SP 密度只有 0.36，且一次 swap 就从 1.00 掉到 0.8 → **SP 的 SA 必须用构造性初值 + 显式面积项**。
- **2026-10-29** 确定先用「SP/行铺砌 + SA + 显式约束层」拿到可行解，ML 作为 warm start 后加。
