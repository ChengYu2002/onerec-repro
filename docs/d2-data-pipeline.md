# D2 数据管线：把 3.76 亿条曝光变成无穿越、可复现、能高速采样的训练底座

状态：已实现，待 H800 验证
分支：`feature/d2-data-pipeline`　关联：`docs/plan.md` §3.2–§3.6、§8.4、§9；`reports/data_audit.md`；`docs/decisions.md`

## 1. 背景与问题

D1 已完成：26 周 `ur0.01` 数据、元数据和 embedding 齐全，`place=0` 被定为推荐 feed（`configs/data/ur001.yaml`，依据见 `docs/decisions.md` 与 `reports/data_audit.md` §2）。实测规模：全版面 376,040,151 条曝光、99,956 个用户、12,012,895 个 item；feed 内 191,185,450 条曝光、98,686 个用户、8,355,406 个 item。

现在这些数据还只是 26 个按周切分的 parquet 文件，训练用不了。缺三样东西：

1. **一个按时间排好序的事件流**。数据没有时间戳，唯一的时间信息是「按周分文件、文件内按时间递增」（plan §3.1，已由 D1 核实 schema 只有 12 列、无时间字段）。一旦在读取过程中丢掉原始行序，时间序就永久丢失、且无法从数据本身恢复。
2. **因果标签**。分位 q 是 plan 里被复用最多的一个量：SFT 目标（§3.3）、encoder 正反馈通路（§3.3）、曝光 GAUC 的正负例划分（§5）、V2 的时长感知 reward shaping（§4.7）全都依赖它。它算错不会抛异常——loss 照常下降、指标照常有值，而后续 12 天的全部结论一起错。
3. **一个不卡 CPU 的采样器**。plan §3.6 的设计是整份数据常驻显存、用 `searchsorted` + `gather` 在卡上拼 context，不走 DataLoader。

本文档覆盖 plan §9 排给 D2 的四个模块与两个关键测试。

## 2. 目标与非目标

目标：

1. `build_events.py`：26 周 parquet → 按 (user, 时间) 排序的 CSR 事件流，**保留全部版面**（理由见 §4.1），落盘为可重复加载的产物。
2. `labels.py`：时长桶、按周滚动的因果分位 q、正反馈标记、SFT 目标标记。
3. `splits.py`：周级划分（train 00–23 / val 24 / test 25），week 00–01 只作历史不产生目标。
4. `gpu_store.py` + 采样器：CSR 张量常驻 device，`searchsorted` + `gather` 构造 §3.5 的 277 位置 context。
5. `request_idx`（§3.4 的伪 session）：与事件流一起产出，定义见 §4.1。
6. 测试：`test_no_leakage`、`test_quantile_causal`，外加本文档 §5 每行失败模式至少一个测试。

非目标：

- **语义 ID / tokenizer**（D3）。本阶段 `item_idx` 只是 item 的稠密整数下标，不是 SID。
- **§4.2 共享输入层的 embedding 组装**（D5）。D2 只负责产出「能被 §4.2 索引的字段」，不碰 `nn.Embedding`。
- **真实吞吐验收**。本机无 CUDA，见 §6。

## 3. 设计红线（不变量）

1. **不穿越**（AGENTS.md 不变量 1）：构造目标 t 的 context 只用严格早于 t 的事件；q 只用目标所在周**之前**的周。
2. **测试周隔离**（不变量 3）：`week_25` 的路径不得出现在本阶段任何代码路径里；读取前按白名单断言。
3. **`splits.py` 受保护**（不变量 2）：本次是首次创建；此后修改须 `[EVAL-CHANGE]`。
4. **超参进 config**（不变量 4）：context 长度、分桶底数、历史下限、q 阈值全部从 yaml 读。
5. **不静默丢数据**（本 skill 红线）：任何被过滤、无法分桶、q 缺失的行都要计数并写进产出报告，不允许悄悄消失。
6. **行序即时序**：原始行号必须在任何过滤之前取得，并随行一路带到底。

## 4. 方案

### 4.1 `build_events.py`

**为什么保留全部版面。** plan §3.5 的 short 通路写明「最近 20 条事件，任何 place 都算，包括没有反馈的」。如果 build_events 只留 feed，short 通路就退化成了 feed 内历史，和 plan 不一致。所以事件流存全部 376M 行，`place` 作为一列保留（这也正是 §3.6 的字段清单里有 `place(uint8)` 的原因）。feed 过滤只作用在两处：**目标样本的选取**，和**正反馈通路**（§4.2）。

**读取与排序。** 对 week 00–24 逐周 `scan_parquet`：

1. `with_row_index("row")` —— **在任何 `filter` 之前**，这是本模块最容易出错的一行。
2. 加 `week` 常量列。
3. 不过滤版面，全列保留。
4. 全局按 `(user_id, week, row)` 排序 → 这就是每个用户的时间序。

**产物**（CSR，`artifacts/events/`，npy + 一份 json 元信息）：

| 数组 | dtype | 长度 | 含义 |
|---|---|---|---|
| `user_ptr` | int64 | N_user+1 | 用户 u 的事件区间 `[user_ptr[u], user_ptr[u+1])` |
| `item_idx` | int32 | N_event | item 的稠密下标 |
| `timespent` | uint8 | N_event | 原值，255 为右删失 |
| `flags` | uint8 | N_event | 6 个反馈字段的位图，位序固定并写进 json |
| `place` | uint8 | N_event | 版面 |
| `week` | uint8 | N_event | 所在周，q 的因果检查要用 |
| `q` | float16 | N_event | 由 `labels.py` 回填，缺失为 NaN |
| `is_pos` | bool | N_event | 由 `labels.py` 回填 |
| `pos_ptr` / `pos_idx` | int64 / int32 | N_user+1 / N_pos | 每个用户正反馈事件在上面数组里的下标，同样 CSR |
| `request_idx` | int32 | N_event | 伪 session 编号，非 feed 行为 -1 |

**`request_idx`（§3.4 伪 session）**　同一用户在 feed 内按时间序每连续 5 条曝光编为一个请求：`request_idx = (该用户该周内的 feed 序号) // 5`，再与 (user, week) 组合成全局唯一编号。非 feed 行记 -1。

两处 `ASSUMPTION`，plan §3.4 没写明：① **请求不跨周**——一个请求是一次刷新行为，跨周文件把两次会话拼成一个请求没有物理意义；② 每周末尾不足 5 条的那组仍算一个请求，但在 json 里记下这类短请求的比例，D9 用到时可以选择丢弃。两条都会写进 `docs/decisions.md`。

内存估算：376M × (4+1+1+1+1+2+1+4) = **约 5.6 GB**（常驻 device 的实际占用见 §4.4，还要加上 `user_ptr`、`pos_idx`、`targets`，全量约 7 GB），与 plan §3.1 的估计一致，单卡显存放得下。

**幂等与可恢复**：按用户 id 取模分 shard 写入临时目录，全部完成后原子 `rename` 到目标目录；已存在且 json 里的输入指纹一致时直接跳过。中断不会留下半份产物。

**入口**：`scripts/build_events.sh`，形状与 `run_audit.sh` 一致（读 `VK_LSVD_DIR`、
相对路径转绝对、`exec uv run --locked python -m onerec.data.build_events`）。参数只有
`--config`、`--output`、`--weeks`；`--weeks` 接受 `0-3` / `0,2,5` / `0-1,5`，缺省读全部可读周。

**刻意没有 `--resume`。** 事件流要对全部事件做一次全局排序，没有可续的中间态可言。
AGENTS.md 不变量 6 针对的是训练脚本；这里用幂等来换：产物先写临时目录再原子 rename，
中断不留半份，指纹一致时重跑直接复用（实测 0.16 s 返回）。

### 4.2 `labels.py`

**时长桶**　b = ⌊log2(duration + 1e-6)⌋。D1 实测 duration 范围 5–180，所以 b ∈ {2,…,7}，共 6 个桶——plan §2.4 预估的「约 8 个桶」是按 1–255 算的，实际用不到两端。无 duration 的 item 不分桶，计数后 q 记缺失。

**因果分位 q**　对第 w 周的一条曝光 p：取同一用户、**同一桶、第 w 周之前**的 timespent 经验分布，算 p 的分位。按周滚动：处理第 w 周时，分布只累加 week < w 的数据。历史少于 `min_history`（默认 5）条记为缺失（NaN），不是 0。

**q 的分布只用 feed 内历史**（需你确认，见 §9）。D1 的 §2 显示各版面 timespent 中位数从 3 秒（place=7）到 26 秒（place=10）不等，把它们混进同一个经验分布，分位就失去了「这个用户在这个版面上看得算久还是算短」的含义。

**右删失**（你已拍板）：timespent=255 是 uint8 封顶而非真实值（D1 实测 255 有 77,272 条、0.0404%，且 181–254 连续分布）。做法：① 这类行在 `flags` 里置 `censored` 位；② 算 q 时取 `P(T < 255)` 作为下界；③ 评估按 plan §5 单列统计。

**实现与内存**：按 (user, bucket) 维护 timespent 的 256 格计数直方图。全量 100k 用户 × 6 桶 × 256 格 × uint32 = 614 MB，本机 32 GB 放得下，但仍按用户分块处理以给出确定的内存上界。

**标记**（阈值全部进 config）：

- `is_pos`（encoder 正反馈通路）：`q ≥ 0.75` 或 like/share/bookmark/click_on_author 命中其一，且未点踩。**限 feed 内**。
- `is_sft_target`（RSFT 目标）：feed 内、`q ≥ 0.5`、未点踩。

### 4.3 `splits.py`（受保护）

train = week 00–23，val = week 24，test = week 25。week 00–01 只作历史、不产生目标（§3.2，reward shaping 需要前几周分布）。模块暴露「某周是否可读」的白名单；test 周在本阶段一律不可读，由 `scripts/final_eval.sh` 单独开。

### 4.4 `gpu_store.py` + 采样器

- 所有数组 `torch.tensor` 到 config 指定的 device（`cuda` / `cpu`，本机走 `cpu`）。
- 采样一个 batch：从合格目标索引里取 `(user, target_pos)`；
  - **static**：1 个位置，age/gender/geo
  - **short**：`target_pos` 之前的最近 20 条，任何 place
  - **positive**：用 `searchsorted(pos_idx[pos_ptr[u]:pos_ptr[u+1]], target_pos)` 定位，取之前的最近 256 条
  - 合计 277 个位置（§3.5）；不足处 pad 并给 mask
- 严格不等号：取的是 `< target_pos`，不是 `≤`。这是 `test_no_leakage` 的核心断言。
- `EventStore(..., stage=...)` **必填**：目标池 = `is_sft_target` ∩ `splits.target_weeks(stage)`。
  历史周（week 00–01）和验证周都不进训练池。漏传 stage 是 `TypeError`，不是悄悄用全集。
- 采样流是实例状态，连续 `sample()` 往前推进；`sample(seed=...)` 重置，供测试做确定性单次采样。
  `state_dict()` / `load_state_dict()` 让采样流随 checkpoint 存取——不变量 6 的 `--resume auto`
  要求续跑后仍可复现，生成器状态不进 checkpoint 的话，这条只在不中断时成立。
- `estimate_bytes()` 在分配之前算出常驻字节数（纯 numpy），`required_bytes()` 报告分配后的
  实际占用，两者必须相等。只按事件数估会偏小，而 §5 承诺报错时给出的是真实数字。
- `targets` 可以由调用方自己给，但同样要过 `check_targets`：下标范围、所属周、是否在 feed 内。
  只校验自动生成的池等于留了一个逃生舱，而逃生舱正是最容易被当成「我知道自己在做什么」的地方。
- 不用 DataLoader；context 构造只有这一处代码。

### 4.5 配置

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `feed_place` | `0` | 已有，D1 定 |
| `bucket_log_base` | `2` | 时长桶底数（plan §2.4） |
| `min_history` | `5` | 算 q 所需的最少历史条数，少于则 q 缺失 |
| `pos_threshold` | `0.75` | `is_pos` 的 q 阈值 |
| `sft_threshold` | `0.5` | `is_sft_target` 的 q 阈值 |
| `ctx_short` | `20` | short 通路长度 |
| `ctx_positive` | `256` | positive 通路长度（V2 消融时到 1024） |
| `request_size` | `5` | 伪 session 的曝光数（§3.4） |
| `censor_value` | `255` | timespent 的右删失哨兵值 |
| `device` | `cpu` | `gpu_store` 的 device，H800 上改 `cuda` |
| `seed` | 从 config 读 | 采样器可复现 |

### 4.6 兼容与迁移

本阶段是首次产出，无旧数据。产物目录带 json 指纹（输入文件名 + 行数 + 配置哈希），配置变更后指纹不匹配会拒绝复用并提示重建，不会拿旧产物配新配置。按 plan §7.3，产物推到私有 HF repo 或对象存储，两台机器都从那里拉。

## 5. 失败模式与预期行为

| 故障或情况 | 预期行为 | 记录 |
|---|---|---|
| 在 `filter` 之后才取行号，时间序被打乱 | 测试钉住：构造一份「过滤会改变行序」的固件，断言事件流顺序与原始行序一致 | `test_build_events_preserves_row_order` |
| `week_25` 被读进训练路径 | 读取前按白名单断言，命中即抛异常退出，不产出任何文件 | `test_test_week_is_isolated` |
| q 的来源周 ≥ 目标周 | 手算对拍 + 显式断言 `source_week < target_week` | `test_quantile_causal` |
| context 含有不早于目标的事件 | 抽 1 万目标断言下标严格小于；正反馈通路同样 | `test_no_leakage` |
| 用户历史少于 `min_history` | q = NaN 并计数，**不当成 0**；下游遇到 NaN 必须显式处理 | 产出报告的「q 缺失」行数 |
| item 无 duration，无法分桶 | 计数并报告，该行 q 缺失；不丢行 | 产出报告 |
| timespent 触顶 255 | 置 `censored` 位，q 取 `P(T<255)` 下界 | `flags` 位 + 报告比例 |
| 进程中途被杀 | 临时目录内的半成品不会被 rename，重跑从头产出；已完成的 shard 按指纹跳过 | json 指纹 |
| 磁盘不足 | 写临时目录时失败即抛，目标目录保持上一版完整产物 | 异常信息含剩余空间 |
| 显存不足 | `gpu_store` 启动时按字段算出所需字节并与可用显存比较，不足则报错给出数字，**不静默降级到 CPU** | 启动日志 |
| 重复 `(user_id, item_id)` | D1 已实测为 0；仍保留断言，出现即报错而非去重 | 异常信息 |
| `request_idx` 跨周或跨用户串号 | 测试钉住：请求编号在 (user, week) 内连续、不跨界；非 feed 行恒为 -1 | `test_request_idx_does_not_cross_week` |
| **目标池越界到不该用的周** | 目标池按 stage 限定在 `target_weeks(stage)`；漏传 stage 直接 `TypeError`，池为空时报错并说明阶段 | `test_target_pool_respects_stage`、`test_stage_must_be_given`、`test_empty_stage_pool_raises` |
| **连续采样返回同一批样本** | 生成器是实例状态并持续推进；同一种子的独立运行仍能复现整个 batch 序列 | `test_consecutive_samples_differ`、`test_sample_sequence_is_reproducible_from_seed` |
| **续跑后采样流错位** | 生成器状态随 checkpoint 存取，阶段不一致时拒绝加载 | `test_sampler_state_round_trips` |
| **用户没有正反馈导致越界** | 先钳到合法下标再 gather；空区间给全零掩码。只在末尾用户身上出现，小样本看不见 | `test_empty_positive_history_is_safe` |
| **周文件缺失** | 缺周一律报错，默认全扫也不例外。要跑子集就显式传 `weeks`，让「少读哪几周」成为声明而不是意外 | `test_explicit_weeks_must_all_exist`、`test_default_requires_every_expected_week` |
| **自定义 targets 绕过周隔离** | 调用方自己传的目标池同样校验：下标范围、所属周必须在 `target_weeks(stage)` 内、必须在 feed 内 | `test_custom_targets_must_match_stage`、`test_custom_targets_are_range_checked`、`test_custom_targets_must_be_in_feed` |
| **入口把测试周敲进 `--weeks`** | `--weeks 0-25` 这类写法由 `splits.assert_week_allowed` 拦下，入口退出码 2，不产出任何目录（不变量 3） | `test_cli_refuses_the_test_week` |
| **`--output` 路径写不出去** | 在扫描之前就检查并报错。全量是 3.76 亿行的全局排序，打错的路径不该在一小时之后才暴露 | `test_output_is_checked_before_scanning` |
| **显存检查发生在分配之后** | 用 `estimate_bytes` 在任何张量落到 device 之前算出需求并比较 | `test_capacity_is_checked_before_allocation` |
| 配置变更后复用旧产物 | 指纹不匹配 → 拒绝复用并提示重建 | json 指纹 |

## 6. 验收标准

本地可验证（CPU、`tests/fixtures/` 小型合成数据，1 分钟内跑完）：

- `make test` 全绿，新增测试覆盖 §5 每一行
- `make lint` 干净
- `test_quantile_causal`：人工构造序列，手算 q 与代码逐值相等
- `test_no_leakage`：抽样目标，context 下标严格小于目标下标、正反馈通路无未来事件、q 来源周小于目标周
- 小样本（week 00–02）全链路跑通，产出报告的各项计数与 D1 审计对得上

必须在 H800 上验证（本机无 CUDA，MPS 上的数字无参考价值）：

- 全量 `build_events` 的耗时、峰值内存、产物大小
- `gpu_store` 实际显存占用与 4.1 的 4.1 GB 估算是否一致
- **采样器 ≥ 5 万样本/s**——按你拍板的默认，这条从 D2 验收摘到 D5，与 D5 的吞吐实测一起回填 plan §7.1

## 7. 实施步骤

1. 本设计文档（等你确认 §9 的两个问题）。
2. 写测试：`test_quantile_causal`、`test_no_leakage`、`test_build_events_preserves_row_order`、`test_test_week_is_isolated`、`test_request_idx_does_not_cross_week`，先给你 review。
3. `build_events.py` → `labels.py` → `splits.py` → `gpu_store.py` + 采样器。
4. 小样本（week 00–02）端到端跑通，计数与 D1 对账。
5. 全量预处理与吞吐验证放 H800（你拍板的默认 #3）。

## 8. 实现状态与验证记录

- [x] 设计文档
- [x] 测试（22 个，`tests/test_data_pipeline.py`）
- [x] `config.py`、`splits.py`、`build_events.py`、`labels.py`、`gpu_store.py`
- [x] 小样本端到端（week 00–02，真实数据）
- [ ] H800 全量与吞吐

**本地验证**（MacBook Pro，32 GB，无 CUDA）

`make test`：34 个测试通过，1.5 s。`make lint`：干净。

小样本端到端 `week 00–02`，`uv run python -I` 跑 `build_events` → `labels` → `EventStore.sample`：

| 项 | 实测 | 与 D1 对账 |
|---|---|---|
| `rows_total` | 38,918,559 | D1 三周行数之和 9,904,298 + 14,426,873 + 14,587,388 = 38,918,559，**完全一致** |
| `rows_feed` | 21,605,843（55.5%） | D1 全 25 周的 feed 占比 50.84%，前三周偏高，合理 |
| `users` | 91,726 | D1 的按周用户数 80,762 / 84,057 / 84,485，三周并集量级相符 |
| `items` | 2,242,616 | 同上 |
| `requests` | 4,421,129，其中短请求 192,798（4.4%） | 新增口径，D1 无对应项 |
| `q` 缺失（feed 内） | 6,584,489（30.5%） | week_00 的 feed 行没有任何更早的周，必然缺失；余下约 120 万是 `min_history` 不足 |
| `censored` | 34,116 | D1 的 timespent=255 是 feed 内 0.0404%，本项统计全版面，口径不同，量级相符 |
| `is_pos` / `is_sft_target` | 4,526,433 / 8,038,940 | 有 q 的 feed 行 1502 万里 53.5% 达到 q≥0.5，与分位的构造一致 |
| 耗时 | `build_events` 约 70 s；`labels` 15.1 s | — |
| 穿越检查 | 抽 4096 个目标，short 有效位置 81,914、positive 372,191，**穿越 0** | — |

**实现过程中发现并修掉的一个真 bug**：`labels.py` 最初按「相邻同值」给 (user, bucket) 分组，
但事件流按 (user, week) 排序，同一用户的桶在时间序上是交错的，于是每个组被切成碎片、
历史严重缺失——小样本上表现为 feed 内 **99.99% 的 q 缺失**。固件原本每个用户只有一个桶，
完全看不出这个问题。修法是先按 (user, bucket) lexsort 聚齐；固件补了一条跨桶的曝光，
并新增 `test_quantile_groups_are_gathered_across_buckets` 钉住它。顺带让 `labels` 快了 15 倍
（225 s → 15.1 s）。

**第二轮：按 code review 修四条（2026-12-15）**

review 指出四处问题，逐条核实后全部成立，已修并补回归测试。43 个测试通过。

| # | 问题 | 复核 | 修法 |
|---|---|---|---|
| P1 | 默认目标池混入历史周和验证周 | 属实。真实三周产物里 week_01 贡献 3,925,917 个目标、week_02 贡献 4,113,023 个 | `stage` 必填，池按 `target_weeks(stage)` 限定。修后 train 池只剩 week 02 的 4,113,023 条 |
| P1 | 连续默认采样返回同一批 | 属实，两次 `sample(8)` 的 target 逐元素相等 | 生成器提升为实例状态；另加 `state_dict` / `load_state_dict` 供 resume |
| P2 | 空正反馈历史越界 | 代码确实不安全，但在这份产物上不触发（最后一个用户恰好有正反馈）。固件补了一个零正反馈的末尾用户后，旧代码直接 `IndexError` | 先钳到合法下标再 gather |
| P2 | 缺周静默缩小输入 | 属实，显式请求 `[0,1]` 而只有 week_00 时返回一周、不报错 | 显式给周时缺一个就报错；默认全扫记进 `weeks_missing` |

review 没提、自己补的两条：`required_bytes()` 原先漏算 `user_ptr` / `pos_idx` / `targets`，
报错时给的数字偏小；以及采样流要进 checkpoint，否则「同一种子可复现」只在不中断时成立，
而 plan §7 对 H800 的判断是「稳定性存疑」。

**两处固件原本没有判别力**，一并修了：

- `test_target_pool_respects_stage` 初版必然通过——固件的目标恰好都落在合法周里。
  把 user 2 在 week_01 的一条曝光的 timespent 从 1 改成 5，让它成为历史周里的目标，
  并在测试里断言「未过滤的池确实含历史周样本」，钉住固件的判别力。
- `test_quantile_ignores_other_places` 同样什么也没证明：原来三条都是 timespent=1，
  混不混入 place=1 那条 ts=9 都给 q=0。改后第三条是 feed 内 7/7=1.0、混入则 7/8=0.875。

四条修法都做了反向验证：退回旧实现后 `test_target_pool_respects_stage`、
`test_consecutive_samples_differ`、`test_empty_positive_history_is_safe`、
`test_explicit_weeks_must_all_exist` 分别变红。

修后真实三周复跑：train 目标池只含 week 02；`required_bytes` 738 MiB（三周，全量按比例约 7 GB）；
连续两次采样不再相同；抽 4096 个目标，short 有效 81,917、positive 499,826，**穿越 0**。

**第三轮：复验后的三条（2026-12-15）**

review 复验 `6ee08a4` 确认四条修复都生效，又指出三处。逐条核实后全部成立，已修。48 个测试通过。

| # | 问题 | 复核 | 修法 |
|---|---|---|---|
| P1 | 自定义 `targets` 仍能绕过周隔离 | 属实，而且**本文档上一轮新增的 `test_empty_positive_history_is_safe` 用的正是这个后门**——它把 user 3 在 week 00/01 的行当成训练目标传了进去 | 新增 `check_targets`：下标范围、所属周、是否在 feed 内 |
| P2 | 显存检查发生在分配之后 | 属实，`_check_capacity` 排在 11 个 `to(device)` 之后 | 新增 `estimate_bytes`（纯 numpy），在任何分配之前检查 |
| P2 | 默认全量预处理缺周时仍继续 | 属实，只放 week_00 时默认调用照常产出，只把 24 周记进 `weeks_missing` | 缺周一律报错；跑子集显式传 `weeks`。`weeks_missing` 字段随之删除 |

顺带清掉一处上一轮重打补丁留下的重复赋值（`in_stage` 被算了两次，无副作用但已在 `6ee08a4` 里）。

为了让「自定义 targets」这条修法不至于把测试逼回后门，固件里的 user 3 改成了
**week_00 五条（桶 5，timespent 1–5）+ week_02 一条 timespent=3**：那条 q = 3/5 = 0.6，
≥ `sft_threshold` 0.5 所以是合法训练目标，又 < `pos_threshold` 0.75 且无显式反馈，
所以 user 3 始终零正反馈——空正反馈通路这条路仍然测得到，但走的是正门。
另外补了一条落在 week_02 的非 feed 曝光，否则「目标必须在 feed 内」那条会先撞上周检查。

五条新测试都做了反向验证：退回旧实现后 `test_custom_targets_must_match_stage`、
`test_custom_targets_are_range_checked`、`test_custom_targets_must_be_in_feed`、
`test_capacity_is_checked_before_allocation`、`test_default_requires_every_expected_week`
全部变红。显存那条用 monkeypatch 探针记录「检查发生时有没有张量已经分配」，
而不是只比对字节数——否则它对顺序没有判别力。

修后真实三周从零重跑：`build_events` 12.3 s、`labels` 15.6 s、train 目标池只含 week 02、
`required_bytes` 738 MiB、连续采样不同、4096 个目标穿越 0。

**第四轮：全量预处理入口（2026-12-15）**

补 `scripts/build_events.sh` + `python -m onerec.data.build_events`，54 个测试通过。
实跑时发现一处原先没想到的失败模式：`--output` 打错时，**先把三周真实数据全量扫描排序、
11.8 s 之后才在 rename 那一步失败**。全量 25 周意味着这个错要等一小时才暴露。
改成扫描前检查，同一条命令现在 **0.17 s** 返回。

| 实跑（真实数据，`VK_LSVD_DIR=data/vk_lsvd`） | 结果 |
|---|---|
| `--weeks 0-1`，新建产物 | 7.6 s，2433 万条事件（feed 1366 万），8.86 万用户 |
| `--weeks 0-2`，指纹一致 | 0.16 s，复用，不重算 |
| `--weeks 0-25` | 退出码 2，`week_25 是测试周，只能通过 scripts/final_eval.sh 访问` |
| `--output /dev/null/nope` | 退出码 2，0.17 s（修前 11.8 s） |

顺带确认：本机 `data/vk_lsvd` 的 26 周文件是齐的，所以默认不带 `--weeks` 就是全量 25 周。
在这台 Mac 上跑了 5 分钟仍未完成即被中止——**全量预处理不是笔记本的活，是 H800 的活**。

**仍未验证**：全量 25 周的耗时与内存、`gpu_store` 的真实显存占用、采样器 ≥ 5 万样本/s。
本机 CPU 上 `sample(4096)` 是 0.05 s，但这不能外推到 H800 的结论。

## 9. 后续风险与待确认

**已确认（2026-12-15）**

1. **q 的经验分布只用 feed 内历史**。理由见 §4.2：各版面时长尺度差一个数量级，混合会让分位失去语义。代价是跨版面重度用户在 feed 内历史偏少，`min_history` 缺失率上升——小样本跑完后在产出报告里给出实际缺失率。
2. **`request_idx` 在 D2 一起产出**，定义见 §4.1。避免 D9 为它重跑一次全量 build_events。

**已知但本次不处理**

- `min_history` 默认 5 条偏松，可能让早期周的 q 噪声较大。等小样本跑完看缺失率再定是否调整。
- feed 内 76.09% 的 item 曝光少于 10 次（D1 §5）。这影响 D3 的码本大小与 D4 的冷启动指标，不影响 D2。
