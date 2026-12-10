> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 港口引航员潮汐靠泊排班微批梯度累积与重排等价 (`pilot_tide_accum`)

面向深水港引航调度排序场景的纯 Python 3.11 标准库后端服务。系统针对港口引航员潮汐靠泊排班候选批，执行因果水位过滤、高基线吃水富裕度与航道流速缩放、多航道分片 24 位定点十进制排序梯度归约、阵风与潮位漂移隔离、以及 SQLite WAL 规则版本持久化与回滚。

## 本地运行与测试（纯 Python 3.11 标准库）

无需安装任何第三方依赖，在项目根目录直接运行全量单元测试与命令行诊断：

```bash
# 运行全部 55 个单元测试（总耗时 < 1 秒）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本机安装了 pytest，也可直接执行
pytest -q

# 运行端到端潮汐靠泊排班微批累积与五态等价演示
PYTHONPATH=src python3 -m pilot_tide_accum.cli demo --items 32 --micro-batch 8 --seed 9919

# 运行流式 O(N) 吞吐与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m pilot_tide_accum.cli bench --items 400 --batches 10 --seed 9919

# 运行五态等价、迟到分片撤回、乐观锁与版本回滚故障重放
PYTHONPATH=src python3 -m pilot_tide_accum.cli fault-replay --seed 9919

# 启动本地 HTTP API 服务（默认监听 8000）
PYTHONPATH=src python3 -m pilot_tide_accum.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与七个独立业务模块

核心代码位于 `src/pilot_tide_accum/`，由七个无环依赖（DAG）的独立子包与顶层编排器 `orchestrator.py` 组成，各模块均通过公开 `types.py` 与 `api.py` 门面协作：

- `berth_tide_ingest`：接入原始靠泊泊位与引航员候选批，执行潮汐因果水位围栏（拦截超前事件时间戳）、封航区段/空泊位/哨兵吃水掩码清零、顺序无关去重与规范排序。
- `draft_margin_norm`：以锚点中心偏移充分统计量处理高基线吃水富裕度与航道流速特征，避免大偏移相消，提供零方差与空潮窗保护，并支持分片统计量结合律归并。
- `channel_rank_merge`：基于 `decimal.Decimal` 24 位量化精度执行多航道分片排序特征梯度与损失累积，保证逐条、微批、合批、乱序与分片五种拓扑数值与重排结果完全一致，并支持迟到船期零漂移撤回。
- `squall_shift_guard`：监测突发阵风风速与潮位偏移，对超限候选实施隔离并输出告警；对剩余有效候选采用最大值平移指数归一计算排序路由权重，防止极端分值上下溢。
- `roster_weight_step`：维护排班精排四维特征权重，按量化累积缓冲执行微批梯度更新、L2 范数限幅与学习率衰减，在潮汐规则切换或回滚时自动清空旧版本残留缓冲。
- `pilot_epoch_store`：基于 SQLite WAL 持久化 `pilot_epochs`、`berth_commits` 与 `roster_snapshots` 三张表，采用 `BEGIN IMMEDIATE` 与 `rev` 乐观锁保护版本切换、幂等批次去重、撤回记录与滚动快照截断。
- `tide_order_bench`：生成确定性港口引航合成排班负载，提供五态等价对拍验证器与 `tracemalloc` 内存/P95 时延流式压测能力。

## HTTP API 接口与后续演进挂钩

服务暴露标准库 `ThreadingHTTPServer` JSON 接口（统一前缀 `/api/v1/pilotage/`）：

- `GET /healthz`：健康检查与当前激活潮汐规则版本。
- `GET /routes`：返回全部已注册路由说明。
- `POST /api/v1/pilotage/rosters`：提交靠泊排班候选批（支持可选 `micro_batch_size` 切分与 `batch_id` 幂等重放）。
- `GET /api/v1/pilotage/state`：查询当前激活规则版本、精排权重、待提交缓冲与最新滚动快照。
- `GET /api/v1/pilotage/audit?limit=20`：查询历史规则版本、提交账本与阵风隔离告警。
- `POST /api/v1/pilotage/rollback`：带可选 `expected_rev` 乐观锁的版本回滚，并自动隔离旧版下游累积器。

更多设计细节与二期演进挂钩（动态混合微批打包对齐、双版本影子回滚隔离、自适应离群航道降权与增量对账快照）见 `docs/DESIGN.md` 与 `docs/SPEC.md`。

## 容器化部署（可选）

如需在隔离容器中启动 HTTP 服务（宿主机端口 `18468` 映射至容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18468/healthz
docker compose down
```
