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

1. **`pilot_epochs`**：保存版本化潮汐规则（`epoch_version` 主键、乐观锁 `rev`、`watermark_epoch_s`、`max_gust_knots`、`max_tide_drift_m`、`learning_rate`、`max_grad_norm`、`closed_sectors_json`、`is_active`、`notes`）。
2. **`berth_commits`**：以 `(batch_id, epoch_version)` 为复合主键记录批次提交账本，支持幂等重放识别以及 `COMMITTED` -> `RETRACTED` 状态迁移。
3. **`roster_snapshots`**：保存滚动检查点（Top-K 重排结果、`canonical_digest` 与权重 JSON），默认保留最近 64 条，确保持久化空间与查询开销有界。

## 3. HTTP JSON 接口契约

所有响应均返回 `Content-Type: application/json; charset=utf-8`。

| 方法 | 路径 | 请求体 / 查询参数 | 返回状态码 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | 无 | `200` |
| `GET` | `/routes` | 无 | `200` |
| `POST` | `/api/v1/pilotage/rosters` | `{"batch_id": str, "candidates": [...], "micro_batch_size": int?}` | `200` / `400` |
| `GET` | `/api/v1/pilotage/state` | 无 | `200` |
| `GET` | `/api/v1/pilotage/audit` | `?limit=20` (`1..200`) | `200` |
| `POST` | `/api/v1/pilotage/rollback` | `{"target_version": int, "expected_rev": int?}` | `200` / `400` / `404` / `409` |

错误响应统一格式为 `{"error": "<code_name>", "detail": "..."}`，未知路径返回 `404`，方法不匹配返回 `405`，乐观锁冲突返回 `409`。

## 4. 数值验收指标与运维保障

- **五态等价容差**：逐条、微批、整批、乱序、分片五种模式下，均值/方差、量化梯度、权重更新与重排次序最大偏差 `<= 1e-12`（默认实现达到精确 `0.0` 偏差）。
- **迟到撤回精度**：撤回任意已并入航道分片后，剩余累积梯度与未包含该分片的重算结果偏差为 `0.0`。
- **流式内存边界**：连续流式处理微批不保留二次增长的历史明细，峰值内存随单批规模稳定有界。

## 5. 二期扩展接口约定

- `PilotageRouter` 保留 `/api/v1/pilotage/` 命名空间，二期新增混合微批打包接口（如 `/rosters/packed`）、双版本影子回滚接口（如 `/shadow`）与增量对账快照导出（如 `/reconcile`）时无需改动现有端点语义。
- `BerthCommitRecord` 的 `grad_sum_q` 24 位十进制字符串格式可直接支撑离线增量对账与跨节点重放审计。
