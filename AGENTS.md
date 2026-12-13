# AGENTS.md — OneRec V1/V2 近似复现

本文件是所有 coding agent（Codex、Claude Code）的工作规则。完整计划见 `docs/plan.md`，任务里会点名要读的章节。

## 项目一句话
在 VK-LSVD `ur0.01` 子集上近似复现快手 OneRec V1（Technical Report 版）和 V2：语义 ID tokenizer → encoder-decoder / lazy decoder-only → 奖励模型 + ECPO / 时长感知 reward shaping + GBPO。

## 工作方式
- 每次只做任务里写明的范围。看到“顺手可以做”的东西，写进结束报告的“建议”一栏，不要直接做。
- 先写测试，再写实现。测试用 `tests/fixtures/` 里的小型合成数据，必须能在 CPU 上 1 分钟内跑完。
- 结束时必须输出一份报告，包含四部分：改了哪些文件；做了哪些假设；哪些地方和 `docs/plan.md` 不一致；还有哪些没做完。
- 遇到论文或计划里没写清楚的细节，停下来问，不要猜。确实需要先给个默认值才能往下写时，在报告里标成 `ASSUMPTION`。

## 不变量（任何时候都不能违反）
1. **不穿越**：构造目标 t 的 context 时，只能用严格早于 t 的事件。分位 q 只能用目标所在周之前的周的数据计算。
2. **评估代码受保护**：不得修改 `src/onerec/data/splits.py`、`src/onerec/eval/`、`configs/eval/`。确实需要改时，PR 标题加 `[EVAL-CHANGE]`，等人工批准后才能合并。
3. **测试周隔离**：测试周数据只能通过 `scripts/final_eval.sh` 访问。训练和调参脚本里不能出现测试周的路径。
4. **不许硬编码超参数**：所有超参数都放进 `configs/` 下的 yaml。
5. **记录偏离**：凡是和论文不一样的做法，都要在 `docs/decisions.md` 加一行，写清楚论文怎么做、我们怎么做、为什么。
6. **训练脚本可续跑**：所有训练脚本必须支持 `--resume auto` 和 `--max-minutes`，checkpoint 间隔不超过 15 分钟。
7. **以下几件事由人决定，agent 只负责提供数据**：选哪个 place 作为推荐 feed；训练/验证/测试周怎么划分；正反馈和 RSFT 目标怎么定义；评估协议。

## 技术约定
- Python 3.11，依赖用 `uv` 管理，锁文件要提交。
- 数据处理用 Polars；大文件一律 `scan_parquet` 懒加载，不要整表 `read_parquet` 进内存。
- 模型用 PyTorch 2.x，bf16。不引入 HF Transformers 的模型类，自己实现 attention 和 block，方便和论文逐项对照。
- 随机种子统一从 config 读取。凡是会影响结果的代码路径，都要可复现。
- 张量形状写在函数 docstring 里，例如 `ctx: [B, L_ctx, d]`。
- 日志：W&B offline 模式或 TensorBoard，二选一，由 config 决定。

## 目录
```
src/onerec/{data,tokenizer,models,train,eval,utils}/
configs/{data,tokenizer,model,train,align,eval}/
tests/            scripts/            reports/            docs/
```

## 常用命令
- `make setup`：安装环境
- `make test`：跑全部测试
- `make lint`：ruff 检查和格式化

## 数据位置
原始数据放在环境变量 `VK_LSVD_DIR` 指向的目录，代码里不能写死路径。
