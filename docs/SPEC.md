# 接口与数据规格说明书 (`pilot_tide_accum`)

## 1. 核心数据契约

### 1.1 靠泊排班候选 (`TideBerthCandidate`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `vessel_id` | `str` | 船舶编号（空字符串触发空泊位掩码） |
| `berth_id` | `str` | 目标泊位编号（空字符串触发空泊位掩码） |
| `pilot_id` | `str` | 持证引航员编号 |
| `tide_window_id` | `str` | 潮汐作业窗口编号 |
| `channel_sector` | `str` | 航道区段标识（如 `NORTH_CH`、`DEEP_BASIN`） |
| `event_epoch_s` | `int` | 观测事件 Unix 秒级时间戳，受因果水位 `watermark_epoch_s` 约束 |
| `draft_margin_m` | `float` | 吃水富裕度（支持 `1e8`+ 高基线偏移；`<= -900.0` 视为哨兵缺失值） |
| `current_velocity_kn` | `float` | 航道流速（节） |
| `tug_readiness` | `float` | 拖轮就绪度 `[0, 1]` |
| `pilot_recency_score` | `float` | 引航员近期航道熟悉度 `[0, 1]` |
| `rank_label` | `float` | 目标调度优先级标签 |
| `base_logit` | `float` | 上游粗排打分（允许极端大/小数值） |
| `gust_knots` | `float` | 实时阵风风速（节） |
| `tide_drift_m` | `float` | 实测潮位偏离预报值（米） |
| `berth_closed` | `bool` | 泊位是否临时封航 |
| `is_padding` | `bool` | 是否为定长微批填充占位行 |

### 1.2 排序模型权重 (`FeatureWeights`)

四维精排线性特征按固定顺序映射为 `(draft_margin, current_velocity, tug_readiness, pilot_recency)`，附带 `epoch_version` 与递增 `step_index`。

## 2. SQLite WAL 持久化表结构 (`pilot_epoch_store`)

1. **`pilot_epochs`**：保存版本化潮汐规则（`epoch_version` 主键、乐观锁 `rev`、`watermark_epoch_s`、`max_gust_knots`、`max_tide_drift_m`、`learning_rate`、`max_grad_norm`、`closed_sectors_json`、`is_active`、`notes`、`seed_weights_json`）。`seed_weights_json` 持久化该版本首次投影的四维权重种子，保证重启后按账本重放得到同一权重轨迹。
2. **`berth_commits`**：以 `(batch_id, epoch_version)` 复合主键记录批次提交账本，支持幂等重放识别以及 `COMMITTED` -> `RETRACTED`（迟到改期撤回）/ `VOIDED`（潮汐规则回滚作废）状态迁移。除 24 位梯度和权重 JSON 外，还持久化 `loss_sum_q`、`score_sum_q`、`rank_payload_json`（含每条榜单的 `score_q`/`residual_q` 与信道）以及 `voided_at_s`/`void_reason`/`withdrawn_at_s`/`withdrawal_id` 审计列，支撑重启后的精确整批重算。
3. **`roster_snapshots`**：保存滚动检查点（Top-K 重排结果、`canonical_digest` 与权重 JSON），写入时默认保留最近 64 条（`max_snapshots` 可配），确保持久化空间与查询开销有界；对账时另按迟来复核窗口执行年龄保留策略（默认 7 天，撤回窗口内的旧榜额外保护），每条快照的保留/删除依据写入对账报告 `retention.decisions`。
4. **`withdrawal_records`**：每笔迟到撤回一条不可变回执（`withdrawal_id` 主键、`batch_id`、`epoch_version`、前后 digest、扣减数/剩余数、`conclusion`、`report_digest` 与量化对账载荷 `payload_json`）。同一 `withdrawal_id` 在进程重启前后通过 `/reconcile?withdrawal_id=` 返回完全一致的结论与摘要 digest。

回滚 `target_version` 时，同一 `BEGIN IMMEDIATE` 事务内将所有 `epoch_version > target_version AND status='COMMITTED'` 的批次置为 `VOIDED` 并记录 `void_reason='epoch_rollback_to_<target>'`；对账与审计仅把 `COMMITTED` 计入有效合计，但在 `voided_batches`/`invalidated_batches` 中显式标明全部作废批次。

## 3. HTTP JSON 接口契约

所有响应均返回 `Content-Type: application/json; charset=utf-8`。

| 方法 | 路径 | 请求体 / 查询参数 | 返回状态码 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | 无 | `200` |
| `GET` | `/routes` | 无 | `200` |
| `POST` | `/api/v1/pilotage/rosters` | `{"batch_id": str, "candidates": [...], "micro_batch_size": int?}` | `200` / `400` |
| `POST` | `/api/v1/pilotage/withdraw` | `{"batch_id": str, "epoch_version": int?, "reason": str?, "requested_by": str?, "withdrawal_id": str?, "now_s": int?}` | `200` / `400` / `404` / `409` |
| `POST` | `/api/v1/pilotage/retract` | 同 `/withdraw`（别名） | `200` / `400` / `404` / `409` |
| `POST` | `/api/v1/pilotage/rosters/withdraw`、`/rosters/retract` | 同 `/withdraw`（别名） | 同上 |
| `POST` | `/api/v1/pilotage/rosters/<batch_id>/withdraw`、`/retract` | 无请求体或可选 JSON | 同上 |
| `DELETE` | `/api/v1/pilotage/rosters/<batch_id>` | 无 | `200` / `404` / `409` |
| `GET` | `/api/v1/pilotage/state` | 无 | `200` |
| `GET` | `/api/v1/pilotage/audit` | `?limit=20` (`1..200`) | `200` |
| `GET`/`POST` | `/api/v1/pilotage/reconcile` | 查询/体：`withdrawal_id`、`batch_id`、`epoch_version`、`now_s`、`retention_seconds`、`apply_retention` | `200` / `400` / `404` |
| `GET`/`POST` | `/api/v1/pilotage/inventory`（别名 `/channels/inventory`） | `epoch_version?` | `200` |
| `GET`/`POST` | `/api/v1/pilotage/retention` | `now_s?`、`review_window_s?`、`apply?`、`keep_recent_count?` | `200` / `400` |
| `POST` | `/api/v1/pilotage/rollback` | `{"target_version": int, "expected_rev": int?}` | `200` / `400` / `404` / `409` |

错误响应统一格式为 `{"error": "<code_name>", "detail": "..."}`，未知路径返回 `404`，方法不匹配返回 `405`，乐观锁冲突返回 `409`（`version_conflict`），撤回已被回滚作废的批次返回 `409`（`batch_state_conflict`）。

`/reconcile` 全局报告的稳定字段包括：`conclusion`（`BALANCED`/`MISMATCH`）、`consistent`/`ok`/`passed`、`report_digest`（不含时间戳的账本指纹）、`voided_batches`/`voided_batch_ids`（回滚作废标记）、`retracted_batches`、`withdrawals[*].verification`、`projection`（剩余有效批次整批重算的 digest、梯度与权重）、`ledger.live_matches_recompute`（在线投影与账本重算是否一致）以及 `retention`（保留时长、依据与逐条决策）。按 `withdrawal_id` 查询时返回该笔撤回的 `MATCHED`/`MISMATCH` 结论、持久化 `report_digest` 与 `before - withdrawn == after` 的量化校验，重启后逐字节一致。

## 4. 数值验收指标与运维保障

- **五态等价容差**：逐条、微批、整批、乱序、分片五种模式下，均值/方差、量化梯度、权重更新与重排次序最大偏差 `<= 1e-12`（默认实现达到精确 `0.0` 偏差）。
- **迟到撤回精度**：撤回任意已并入航道分片后，剩余累积梯度与未包含该分片的重算结果偏差为 `0.0`；批次级撤回以账本中剩余 `COMMITTED` 批次的 24 位量化贡献整批重算，`canonical_digest` 与直接合并剩余分片完全相同，权重沿剩余批次的量化步进重放得到同一轨迹。
- **并发线性一致**：撤回与发布/回滚新规则在编排器同一把可重入锁内串行化，且每次变更后在线榜单/权重均由 SQLite 账本整批重算；任意并发交错的最终状态必等于某一种串行顺序（已由并发对拍测试验证 30/30 次竞态可线性化）。
- **回滚作废可对账**：回滚后所有更高版本的 `COMMITTED` 批次在同一事务内置 `VOIDED`，对账报告显式列出作废批次及其原因/时间，并从有效合计剔除；作废批次不可再撤回（`409 batch_state_conflict`）。
- **重启结论一致**：撤回回执与对账摘要持久化于 `withdrawal_records`，重新打开同一 SQLite 文件后，同一 `withdrawal_id` 的结论、校验与 `report_digest` 以及全局账本指纹保持一致。
- **多航道盘点边界**：`inventory` 以游标逐行读取批次载荷、按航道聚合计数/分值极值与 Top-8，工作集为单批载荷加每航道定长 Top-K；`tracemalloc` 峰值与耗时随数据量线性增长，不保留二次增长的历史明细。
- **旧榜保留依据**：默认保留时长为 7 天迟来复核窗口，叠加写入侧最新 64 条的数量上限；窗口内撤回关联的旧榜在撤回复核期内保护。对账输出每条快照的 `keep_within_review_window`/`keep_withdrawal_review`/`expire_after_review_window` 决策与中文依据，`apply_retention=true` 时才物理删除到期快照。
- **流式内存边界**：连续流式处理微批不保留二次增长的历史明细，峰值内存随单批规模稳定有界。

## 5. 二期扩展接口约定

- `PilotageRouter` 保留 `/api/v1/pilotage/` 命名空间，二期新增混合微批打包接口（如 `/rosters/packed`）、双版本影子回滚接口（如 `/shadow`）与增量对账快照导出（如 `/reconcile`）时无需改动现有端点语义。
- `BerthCommitRecord` 的 `grad_sum_q` 24 位十进制字符串格式可直接支撑离线增量对账与跨节点重放审计。
