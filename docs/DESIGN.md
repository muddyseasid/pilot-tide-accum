# 架构设计文档 (`pilot_tide_accum`)

## 1. 业务背景与核心数值约束

深水港引航排班系统需要在潮汐窗口收窄、航道流速波动和突发阵风改派等多变条件下，对多个航道区段（`NORTH_CH`、`DEEP_BASIN`、`EAST_FAIRWAY`、`OUTER_ANCHOR`）的船舶—泊位—引航员候选对进行精排打分与在线微批梯度更新。调度接入链路受岸桥传感与潮位遥测影响，同一批候选可能以逐条流、微批、整批、乱序或按航道分片抵达。

本工程核心设计目标是保证上述五种执行形态在统计量、排序梯度、权重更新与最终靠泊次序上严格等价，同时将运行时内存维持在 O(N) 有界流式工作集内。

## 2. 模块依赖拓扑（无环 DAG）

所有业务子包均位于 `src/pilot_tide_accum/` 下，严格遵循公开门面导入规范（仅允许跨模块导入 `__init__`、`types` 或 `api`）：

```text
berth_tide_ingest
   └── draft_margin_norm
          ├── channel_rank_merge
          └── squall_shift_guard
                 └── roster_weight_step  (depends on channel_rank_merge, squall_shift_guard)
                        └── pilot_epoch_store  (depends on berth_tide_ingest, channel_rank_merge, roster_weight_step)

tide_order_bench  (depends on berth_tide_ingest, draft_margin_norm, channel_rank_merge, squall_shift_guard, roster_weight_step)
orchestrator      (coordinates all seven subpackages)
```

## 3. 数值对齐与状态隔离机制

### 3.1 因果水位与零贡献掩码
- `BerthTideIngestor` 在接入阶段执行因果时间戳围栏：任何 `event_epoch_s > watermark_epoch_s` 的超前记录被直接拦截，不进入统计量、排序或梯度计算。
- 封航区段、关闭泊位、空泊位填充行及哨兵吃水记录均被赋予 `active_mask=False`、`mask_weight=0.0`，并在所有下游特征缩放、路由权重与梯度归约中保持严格零贡献。
- 原始输入先按规范键预排序再执行 `(vessel_id, berth_id, tide_window_id)` 去重，保证输入打乱不改变去重胜出条目。

### 3.2 高基线偏移安全与充分统计量归并
- `DraftMarginNormalizer` 在 34 位高精度十进制上下文中以最小观测值为锚点，累积一阶与二阶偏移和 `(count, anchor, sum_shifted, sum_sq_shifted)`，避免基准潮位偏移达 `1e8`~`1e9` 量级时的有效数字丢失。
- 合并两个分片统计量时统一重锚定至 `min(anchor_left, anchor_right)`，使合并运算满足交换律与结合律，从而保证逐条、微批、整批与分片统计量完全一致。
- 当有效样本为空或方差低于 `1e-12` 时，返回有限零值特征与显式降级标记，杜绝 `NaN`/`Inf` 传播。

### 3.3 24 位定点量化分片归约与迟到撤回
- `ChannelRankMerger` 在 `localcontext(prec=34)` 下以 `1E-24` 银行家舍入量化每个有效候选的得分、残差、损失和四维梯度，并在分片合并阶段执行精确十进制加法。
- 由于量化十进制加减法严格满足交换律和结合律，任意微批切分与打乱均产生比特级一致的 `canonical_digest` 与重排列表。
- 当某航道分片船期临时变更需撤回时，`retract_shard` 以精确量化减法扣减对应分片累积量并移除相关条目，实现零残留漂移。

### 3.4 阵风隔离与极端分值稳定归一
- `SquallShiftGuard` 依据激活版本规则中的 `max_gust_knots` 与 `max_tide_drift_m` 隔离异常候选并记录结构化告警。
- 对剩余候选计算路由权重时先减去当前有效集最大值 `max_logit`，再在高精度十进制下汇总指数项并归一，确保粗排分值处于 `+1200` 或 `-1200` 时既不溢出也不退化为 `0/0`。

### 3.5 版本规则跨模块传播与回滚隔离
- `PilotEpochStore` 以 SQLite WAL 模式及 `BEGIN IMMEDIATE` 事务管理 `pilot_epochs`、`berth_commits` 与 `roster_snapshots`。
- 编排器将当前激活规则的 `epoch_version`、`watermark_epoch_s`、`max_gust_knots`、`max_tide_drift_m`、`learning_rate`、`max_grad_norm` 与 `closed_sectors` 同步下发给接入、阵风隔离、分片归约与权重步进四个下游模块。
- 发布新版本或执行 `rollback_epoch` 时，校验乐观锁 `rev` 并调用 `RosterWeightStepper.switch_epoch` 立即清空旧版本未提交微批缓冲，阻断跨版本梯度串扰。

## 4. 二期演进挂钩（Phase-2 Extension Hooks）

当前版本在接口与状态模型上预留了三个低耦合演进扩展点，可在不破坏既有契约的前提下平滑接入：

1. **动态混合微批打包对齐**：`PilotTideOrchestrator.submit_roster_batch` 已支持按 `micro_batch_size` 动态切分与跨分片重锚定统计合并，二期可引入多潮汐窗口混排打包器，在异构长度候选组中维持分组掩码零串扰。
2. **双版本影子回滚隔离**：`PilotEpochStore` 与 `RosterWeightStepper` 已将所有提交账本、快照和梯度缓冲按 `epoch_version` 物理键隔离，二期可叠加灰度影子规则槽位，并行评估新旧潮汐规则而互不污染主权重。
3. **自适应离群航道降权与增量对账快照**：`SquallShiftGuard.summarize_sector_risk` 已输出分区段隔离率与权重质量分布，二期可据此动态调节高风险航道的分片权重系数，并将增量撤回链写入滚动对账快照。
