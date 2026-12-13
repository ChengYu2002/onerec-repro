# OneRec V1 / V2 近似复现计划（两周版）

> 周期：2026-12-14（周一）→ 2026-12-27（周日），14 天，每天 5–6 小时人工 + GPU 夜间跑实验
> 算力：2 × H800（主力，稳定性存疑）+ vast.ai（备份 / 并行）
> 编码：Claude Code + Codex
> 目的：① 简历与面试（2–4 月暑期实习投递）；② 为墨大研究课题打底
> 数据：VK-LSVD `ur0.01` 子集（1% 随机用户）

---

## 0. 结论先行（研判）

1. **两周能做完“组件级近似复现”，做不了“指标级复现”。**
   - 能做：语义 ID tokenizer、V1 encoder-decoder、P-Score 奖励模型 + ECPO、V2 lazy decoder-only、scaling 曲线、时长感知 reward shaping + GBPO。这些都在同一份公开数据上，和 baseline 对比。
   - 做不了：线上 A/B、on-policy 真实反馈闭环、多模态大模型 tokenizer（VK 不给原始内容）、十亿级样本和 B 级以上模型的真实收益。这些在简历和面试里要如实说明。

2. **“V1”有两份文献，以 Technical Report 为主线。**
   - 2502.18965（V1 论文）：session-wise 生成 + 奖励模型 + IPA/DPO。
   - 2506.13695（Technical Report）：线上版本，改成 point-wise 生成、四路特征 encoder、RQ-Kmeans、P-Score 奖励模型 + ECPO。
   - V2 报告拿来对比的“OneRec-V1”就是 Technical Report 版（它说 ECPO 是 V1 用的）。所以主线按 Technical Report 做，V1 论文的 session-wise + IPA 作为变体（P1）。

3. **算力不是瓶颈，你的审查时间和数据管线的正确性才是。**
   - 粗估全部实验约 60–100 H800 卡时（含失败重跑），2 张卡两周理论可用 672 卡时。
   - vast.ai 定位为“H800 掉线时的备份 + 并行跑消融”，不是主力。详见 §7。

4. **最大的风险是 agent 写出“能跑但是错”的代码**：特征穿越、mask 错位、beam 搜索漏合法性检查、loss 符号反了，以及用同一个奖励模型既训练又打分的自评循环。
   - 对策：测试先行；独立的 judge RM；评估以日志里的真实反馈为主，RM 打分为辅。详见 §8、§10。

5. **V2 的对齐部分有一行可以离线忠实复现。**
   - 日志样本就是 V2 Table 6 里的“传统链路样本”：π_old := sg(π_θ)，比值恒为 1。
   - 此时 GBPO 对正样本退化成最大似然，对负样本退化成 BCE 负类梯度（推导见 §4.7）。
   - 时长感知 reward shaping 也只用日志字段，可以完全照做。缺的只有“OneRec 自己推出去的样本”那一行。

---

## 1. 目标与范围

### 1.1 两周交付物
- 一个公开 repo（新建），能一条命令复现所有表格和图
- `reports/results.md`：主结果表、消融表、scaling 曲线、FLOPs 对比
- `docs/decisions.md`：每一处和论文不同的地方及原因
- `reports/interview_notes.md`：每个模块的设计决策、替代方案、踩过的坑

### 1.2 优先级
| 级别 | 内容 | 不做完的后果 |
|---|---|---|
| **P0** | 数据管线与评估；RQ-Kmeans tokenizer；baseline；V1 enc-dec point-wise SFT；P-Score RM + judge RM；ECPO；V2 lazy decoder；enc-dec vs lazy 对比；reward shaping + GBPO | 项目不成立 |
| **P1** | scaling 曲线（5 个尺寸）；session-wise 变体 + IPA/DPO；context 长度消融 | 故事少一块，可在面试里口头补 |
| **P2** | MoE；RQ-VAE 对比；GBPO item 级 vs token 级 π；弱负样本；KuaiRand / KuaiRec 扩展 | 两周后再说 |

### 1.3 明确不做
- 多模态 LLM + QFormer 的 item 表征（VK 只给 64 维内容 embedding，没有原始内容）
- lifelong 序列通路（100k 长度 + 层次 K-means 压缩），两周内收益不抵成本
- on-policy 闭环（需要模拟器，留到两周后用 KuaiRec 小矩阵或 KuaiSim）
- format reward、industrial reward（离线没有意义或数据里没有对应信号）

---

## 2. 论文要点速查（复现视角）

### 2.1 OneRec V1 论文（arXiv 2502.18965）
- **Tokenizer**：多模态 embedding（与用户行为对齐）→ 残差 **balanced K-means**，每层 K=8192，共 L=3 层。balanced 指每个簇恰好分到 |V|/K 个 item，动机是 RQ-VAE 码分布不均（hourglass 现象）。
- **Session-wise 生成**：一次请求返回的 5–10 个视频算一个 session。训练用 m=5 个目标 item，历史 n=256。
  - 高质量 session 的三个条件：至少看了 5 个；总时长超过阈值（**阈值未披露**）；至少有一次点赞、收藏或分享。
- **模型**：T5 风格 encoder-decoder，decoder 的 FFN 换成 MoE（24 个专家，top-2），推理时约 13% 参数激活。每个 item 的 3 个码前面放一个 BOS。
  - L_NTP 对 m 个 item × 3 层码求和。**层数、隐藏维、头数未披露**。
- **奖励模型**：item 先和 user 做 target attention（e_i = v_i ⊙ u），session 内再做 self-attention，接 4 个 sigmoid tower：swt、vtr、wtr（关注）、ltr（点赞），BCE 求和。
- **IPA**：对每个用户 beam search 出 N=128 个 session，RM 打分，最高的当 chosen、最低的当 rejected。
  - DPO 以上一轮模型为 reference；L = L_NTP + λ·L_DPO；只有 r_DPO=1% 的样本加 DPO 项。**β、λ 未披露**。
- **训练**：Adam，lr 2e-4，A800，bf16。尺寸 0.05B–1B。
- **结果**：离线指标都是 RM 打分（swt/vtr/wtr/ltr 的 mean/max）。
  - 线上 1% 流量：1B+IPA 总观看时长 +1.68%，平均观看时长 +6.56%。
  - 三层码的预测熵依次为 6.00 / 3.71 / 0.048。
  - r_DPO 从 1% 到 5% 都试过，选 1% 是性价比折中。

### 2.2 OneRec Technical Report（arXiv 2506.13695，线上 V1）
- **Tokenizer**：
  - item 表征：miniCPM-V-8B 读 caption、tag、ASR、OCR、封面和 5 帧，得到 1280 个 512 维 token，QFormer（4 层）压成 4 个 query token。
  - 协同对齐：item-pair 来自 u2i（点击目标 × 最近正反馈里协同最相似的 item）和 i2i（Swing 高相似）。损失是 item-to-item 对比学习，加一个用 LLaMA3 解码 caption 的辅助损失。
  - 量化：**RQ-Kmeans，3 层 × 8192**。对比 RQ-VAE（Table 11）：
    - 重建损失：0.0548 → 0.0410
    - 码本利用率：RQ-VAE 为 1.0000/0.9963/0.9958，RQ-Kmeans 三层全 1.0
    - 码分布熵：RQ-VAE 为 8.39/8.48/8.60，RQ-Kmeans 为 8.92/8.78/8.73
- **Encoder 四路特征**：
  - 用户静态特征：uid、性别、年龄等，各 64 维
  - 短期：最近 L_s=20 次交互
  - 正反馈：L_p=256
  - lifelong：最多 10 万条，层次 K-means 压到 2000 条，再用 QFormer 压成 128 个 token
  - 拼接后约 1+20+256+128=405 个位置
- **Decoder**：point-wise，输入 BOS + 一个 item 的语义 ID，每层是 causal self-attn → cross-attn → MoE FFN。
- **模型配置（Table 1）**：
  - 0.015B：4 层，隐藏 128
  - 0.121B：8 层，隐藏 1024，FFN 2048，8 头
  - 0.935B：decoder 用 MoE，24 专家激活 2
  - 2.633B：24 层，encoder 和 decoder 都用 MoE，24 专家激活 4
  - 专家是 SwiGLU；负载均衡用 loss-free 方式（带来 loss 下降 0.2）
- **奖励系统**：
  - P-Score：在 SIM 上做多 tower（ctr、lvtr、ltr、vtr 等），tower 隐状态加 user/item 表征，经 MLP 输出一个分数，所有目标一起用 BCE 训练。
  - 另外两个奖励这次不做：format reward（合法性）和 industrial reward（压低爆款占比）。
- **ECPO**：
  - 每个用户从旧策略采 G 个 item，P-Score 当奖励，组内标准化得到 advantage。
  - 对负 advantage 提前裁剪，δ=0.1，去掉 KL。
  - G 取输出数的约 4 倍：512 好于 128，2048 提升很小。beam search 好于 top-k/top-p；用当前策略当 reference 好于用预训练模型。
- **训练**：
  - RL 样本来自 1% 用户，和 RSFT 同时训练。RSFT 去掉播放时长最低的 50% 曝光 session。
  - 后训练 lr：稀疏参数 1e-4，稠密参数 8e-5；每 1000 步把参数同步给推理服务。
  - 规模：90 台 × 8 卡，每天约 180 亿样本、540 亿 token，约 1000 亿样本收敛。MFU：训练 23.7%，推理 28.8%。
- **scaling 与消融**：
  - 加全量特征：P-Score +28.88%
  - 码本 8K → 32K：P-Score +4.75%
  - Pass@K 随 K 上升：K=8 时 0.0811，512 时 0.3375，1024 时 0.3859
  - **输入用语义 ID 和用 VID 效果相当**（+1.74%），这是我们 encoder 输入只用语义 ID 的依据

### 2.3 OneRec-V2（arXiv 2508.20900）
- **动机**：
  - V1 的 encoder-decoder 在 context 长度 512 时，97.66% 的 FLOPs 花在编码 context 上，解码只占 2.34%。
  - 基于 RM 的 RL 采样效率低，还有 reward hacking 风险。
- **Lazy decoder-only**：
  - Context processor：把用户画像和行为拼成一个序列，每个 token 投影到 d_context = S_kv·L_kv·G_kv·d_head，切成 L_kv 组 K/V，各做 RMSNorm。S_kv=1 时 V=K。
  - KV 共享：第 l 层用第 ⌊l·L_kv/N_layer⌋ 组。
  - Lazy cross-attention：每层没有 K/V 投影，用 GQA（G_kv < H_q）。
  - Block 结构：cross-attn → causal self-attn → FFN，全部 pre-RMSNorm。从第 3 层起 FFN 换成 MoE，负载均衡用 DeepSeek-V3 的无辅助损失方式。
  - 输入 [BOS, s1, s2]，预测 s1, s2, s3。L_Gen 对 3 个 token **取平均**（V1 是求和）。
- **尺寸（dense）**：0.1B（d 640 / 12 层 / 10 头）、1B（1792/18/14）、4B（2944/26/23）、8B（3584/34/28）。
  - MoE：4B 总参 / 0.5B 激活，53 个路由专家 + 1 个共享专家，top-3，专家中间维 1408。
- **FLOPs（1B，Table 2）**：
  - Enc:Dec=1:1：296.36 GFLOPs，loss 3.28
  - 1:2：204.21，loss 3.26
  - naive decoder-only：634.83（没训）
  - **lazy：18.89，loss 3.27**
  - KV 共享组数（Table 3）和 GQA 组数（Table 4）对 loss 几乎没影响，最省的配置是 L_kv=1、S_kv=1、G_kv 取 1–2。
- **Scaling**：
  - loss 从 0.1B 的 3.57 降到 8B 的 3.19。拟合 L(N)=E+A/N^α，E=3.13，A=3660，α=0.489。
  - MoE 4B（0.5B 激活）loss 3.22，好于 2B dense。
  - lr 随尺寸降：0.1B 用 5e-4，1B 用 1.58e-4，8B 用 5.59e-5。
- **训练数据**：快手 2025-08-10 到 08-14 的流式曝光数据。消融 context 约 512，线上 1B 约 3000。同一请求的 k=5 个 item 共享 context 来压缩计算。
- **时长感知 reward shaping**：
  - 分桶：F(d)=⌊log_β(d+ε)⌋，ε=1e-6。
  - q_i：播放时长 p_i 在该用户同桶历史播放时长里的分位。
  - τ_B：batch 内 q 的前 25% 分界。
  - advantage 不归一化：q>τ_B 且没点踩记 +1；点踩记 −1；其余为 0，直接过滤。
- **GBPO**：
  - 目标：J = −E[(1/G)Σ π_θ(o_i|u)/π'_old(o_i|u) · A_i]
  - 边界：A≥0 时 π'_old = max(π_old, sg(π_θ))；A<0 时 π'_old = max(π_old, 1−sg(π_θ))
  - 传统链路样本令 π_old = sg(π_θ)。
  - 论点：负样本的梯度量级 ∝ 1/π_θ，所以比值裁剪挡不住梯度爆炸；GBPO 把梯度限制在 BCE 梯度以内。
  - ECPO 的对照写法：负样本时 π'_old = max(sg(π_θ)/(1+ε+δ), π_old)。
- **消融与线上**：
  - 样本来源（Table 6）：只用传统链路样本，停留时长 +0.165%；加上 OneRec 样本，+0.227%。
  - 奖励来源（Table 7）：RM +0.269%，用户反馈 +0.299%，混合 +0.283%；RM 在互动类指标上更强。
  - V2 对比 V1（5% 流量）：快手停留时长 +0.467%，极速版 +0.741%。线上配置为 1B 模型、context 3000、beam 512，L20 上 36 ms、MFU 62%。
- **作者自己写的局限**：
  - 奖励规则是人工定的
  - 关掉缓存后，冷启动视频曝光大幅下降，内容聚集度上升

### 2.4 论文没披露、需要我们自己定的参数（写进 `docs/decisions.md`）
| 参数 | 来源 | 我们的初始取值 | 是否消融 |
|---|---|---|---|
| V1 层数、隐藏维、头数 | V1 论文 | 参照 Technical Report Table 1 缩小，见 §4.3 | 否 |
| DPO β、λ | V1 论文 | β=0.1，λ=1.0，r_DPO=1% | P1 小扫 |
| 高质量 session 时长阈值 | V1 论文 | 用户自身时长分位 ≥ 0.5 | 否 |
| 码本大小 | 视 item 数而定 | 先按 D1 体检的 item 数定，候选 1024 / 4096 | 是 |
| SID 冲突处理 | 都没写 | 一个 SID 对应多个 item 时按训练期热度展开 | 否，报告冲突率 |
| ECPO 的 ε | 只给了 δ=0.1 | ε=0.2 | 否 |
| GBPO 里的 π 用 item 级还是 token 级 | V2 用 item 级 π(o\|u) | item 级为主，token 级做消融 | P2 |
| 分桶底数 β | V2 写“可配置” | β=2（d 是秒，1–255，约 8 个桶） | 否 |
| SFT 与 RL 的 loss 比例 | 都没写 | λ_RL=0.1 起扫 | 是 |

---

## 3. 数据：VK-LSVD `ur0.01`

### 3.1 已知事实（来自数据卡和论文）
- 全量：1000 万用户、19,627,601 个视频、约 407.7 亿条交互，跨度 6 个月；Apache 2.0；全量 452 GB。
- `ur0.01` 按比例估计约 **4.08 亿条交互、10 万用户**，平均每个用户约 4000 条。按每条 10 字节存，**约 4 GB，整份能放进一张卡的显存**。
- 交互字段：`user_id, item_id, place, platform, agent, timespent(uint8), like, dislike, share, bookmark, click_on_author, open_comments`。
- **没有时间戳**，只知道按周分文件、文件内按时间递增。**同一 user-item 只出现一次**，重复观看的时长会累加。
- place / platform / agent 是匿名 ID（分别有 24 / 11 / 29 个），没有反查表。
- 用户元数据：age（18–70）、gender、geo（80 个值）。item 元数据：duration（uint8 秒）、author_id。
- 内容 embedding：float16[64]，只用内容训练，不含协同信号；按 SVD 重要性排序，取前若干维都可以用。
- HF 上子集的训练文件是 `week_00`–`week_24`，验证是 `week_25`。**测试周可能没有公开**，D1 核实。

### 3.2 划分
- 训练：week 00–23；验证：week 24；测试：week 25（即 HF 的 validation 文件）。如果 D1 发现测试周已公开，就改用论文的 25/1/1 划分。
- week 00–01 只当历史，不产生训练样本，因为 reward shaping 需要前几周的分布。

### 3.3 标签（全部因果计算）
- **时长桶**：b = ⌊log2(duration + 1e-6)⌋。duration=255 的视频单独打标记，因为是被截断的值，评估时分开统计。
- **分位 q**：每条曝光所在周记为 w，用该用户**第 w 周之前**、同一桶的 timespent 经验分布，算出 p_i 的分位。按周滚动计算，避免穿越。历史少于 5 条的记为缺失。
- **正反馈（给 encoder 正反馈通路用）**：q ≥ 0.75，或者 like / share / bookmark / click_on_author 之一为真，且没有点踩。
- **SFT 目标（RSFT 风格）**：feed 里 q ≥ 0.5 且没点踩的曝光，对应 Technical Report 去掉时长最低 50% 的做法。
- **reward shaping**：严格按 V2，见 §4.7。

### 3.4 feed 识别与伪 session
- D1 先看各 place ID 的占比和反馈率，选出推荐 feed。最可能的是占比最高、like 率中等、timespent 分布像短视频流的那个。
- 结论写进 `decisions.md`。**这一步判断错了，后面全错，必须人工确认。**
- 伪请求：同一用户在 feed 内连续 5 次曝光算一个请求。它有两个用途：V1 的 session-wise 目标，以及 V2 的“同请求 k=5 个 item 共享 context”训练压缩。

### 3.5 Context 构造（V1 和 V2 共用）
对目标曝光 t，只取它之前的事件：
- **static**：1 个 token（age、gender、geo）
- **short**：最近 20 条事件，任何 place 都算，包括没有反馈的
- **positive**：最近 256 条正反馈事件
- 合计 277 个位置。V2 做 context 长度消融时，positive 放到 1024。

### 3.6 显存常驻数据（关键工程设计）
- 预处理成 CSR 格式：`user_ptr`、`item_idx(int32)`、`timespent(uint8)`、`flags(uint8 位图)`、`place(uint8)`、`q(fp16)`、`is_pos(bool)`，再加每个用户的正反馈位置数组。
- 全部 `torch.tensor` 放在 GPU 上。采样 batch 时用 `searchsorted` 和 gather 拼出 context，**不用 DataLoader**。
- 好处有两个：吞吐不会卡在 CPU 上；context 构造只有一处代码，方便测试有没有穿越。

---

## 4. 完整架构

```
                 VK-LSVD ur0.01 (parquet, 26 周)
                              │
              build_events / labels (因果 q, 正反馈, RSFT 目标)
                              │
          ┌───────────────────┴────────────────────┐
          │                                        │
   Tokenizer                                 GPU 常驻事件库 + 采样器
   content emb(64) ─┐                        (static | short20 | pos256)
   i2i pairs ───────┼─ 对齐 MLP → RQ-Kmeans(3 层)        │
   (Swing-lite)     │      → SID 表 + trie               │
                    └────────────────────┬───────────────┘
                                         │ context token = ΣE_l[sid_l] + author + dur + ts + flags + place + pathway
          ┌──────────────────────────────┼───────────────────────────────┐
          │                              │                               │
   V1: Encoder-Decoder            V2: Lazy Decoder-Only            Baselines
   (T5 式, point-wise;            (context processor → 共享 K/V,     Pop / SASRec / 双塔
    session-wise 变体)              GQA lazy cross-attn)
          │                              │
   RSFT (L_NTP 求和)              SFT (L_Gen 取平均)
          │                              │
   P-Score RM ──► ECPO            duration-aware shaping ──► GBPO
   (session RM ──► IPA/DPO, P1)   (传统链路样本, π_old = sg π_θ)
          │                              │
          └──────────── trie 约束 beam search ─► SID → item ─► 评估
                       (HR/NDCG@K, 曝光 GAUC, judge-RM 分, 覆盖率)
```

### 4.1 Tokenizer
1. **协同 i2i 对**：在训练周的 feed 正反馈上，用同一用户相邻 20 条内的共现，按 Swing 方式加权，每个 item 保留 top-20 个邻居。这对应 Technical Report 里 i2i 的 Swing 对，u2i 那一路省略。
2. **对齐 embedding**：内容 embedding（64 维）经过 2 层 MLP 得到 64 维向量，用 in-batch InfoNCE 让 i2i 对互相靠近。再加一项重建原 embedding 的 L2 正则，替代 Technical Report 里的 caption 损失，作用都是防止表示跑偏。
3. **量化**：
   - RQ-Kmeans，3 层，用 faiss GPU，每层在上一层的残差上做 K-means。
   - balanced 变体按 V1 Algorithm 1 的思路：每个簇容量 = N/K；先用 Sinkhorn 求软分配，再按容量做贪心硬分配。
4. **评估**（仿 Table 11）：
   - 每层码本利用率、码分布熵、重建误差
   - 完全冲突率（3 层码全相同的 item 比例）
   - 同前缀内同作者比例（衡量语义一致性）
5. **产物**：`sid[N_item,3]`、`sid→items` 映射（冲突时按热度排序）、前缀 trie（GPU 上用 3 层 bitmask 实现合法性约束）。
6. **消融 E1**：只用内容 embedding / 只用协同 embedding（item2vec）/ 对齐后的 embedding，分别配 RQ-Kmeans 和 balanced。RQ-VAE 放到 P2。

### 4.2 共享输入层
- context token = Σ_{l=1..3} E_l[sid_l] + E_author[hash(author_id) mod 2^18]（64 维后投影）+ E_dur[桶] + E_ts[timespent 分 16 桶] + E_flags[6 位位图] + E_place + E_pathway + 位置编码
- static token = E_age + E_gender + E_geo
- **不用 item ID embedding**。依据是 Technical Report 里语义 ID 输入和 VID 输入效果相当，这样也省下了千万级 item 的 embedding 表。

### 4.3 V1：Encoder-Decoder
- **Encoder**：双向，pre-RMSNorm，SwiGLU。
- **Decoder**：每层 causal self-attn → cross-attn → FFN，结构和 Technical Report 一致。
  - 词表 = 3K，每层码加偏移；解码第 l 步时 mask 掉其他层的 logits。
- **Point-wise（主线）**：输入 [BOS, s1, s2]，目标 [s1, s2, s3]。L_NTP 对 3 个 token **求和**（V1 写法），同时记录平均值，方便和 V2 的 loss 直接比较。
- **Session-wise（P1）**：目标是伪请求里的 5 个 item，排成 [BOS s1 s2 s3] × 5，共 20 个 token。只用满足“高质量”条件的伪请求：至少 3 个 q≥0.5 且有一次互动（条件放宽过，见 decisions）。
- **配置**：
  | 名称 | d | enc 层 | dec 层 | 头 | 非 embedding 参数 |
  |---|---|---|---|---|---|
  | ED-S | 512 | 6 | 6 | 8 | ≈ 44M |
  | ED-M | 768 | 8 | 8 | 12 | ≈ 0.13B |
- **MoE（P2）**：decoder FFN 换成 8 专家 top-2，负载均衡用 loss-free bias 调整。规模缩小了，原文是 24 专家 top-2。
- **优化**：AdamW，lr 2e-4（同 V1），warmup 1000 步，cosine 衰减，bf16，单 epoch 流式训练。

### 4.4 奖励模型（P-Score）与 judge RM
- **输入**：同一套 context，加目标 item。
- **结构**：对正反馈序列做 DIN 式 target attention，再接 MLP。
- **Towers**：
  - vtr（q≥0.5）
  - lvtr（q≥0.75）
  - ltr（like）
  - wtr（click_on_author，近似“关注”，数据里没有关注字段）
  - cmtr（open_comments）
- **P-Score 头**：把各 tower 的隐状态和 user/item 表征拼起来过 MLP，对所有目标一起做 BCE（照 Technical Report）。tower 结构直接复用 KuaiRand 项目里的 MMoE。
- **Judge RM**：换成 PLE 结构、换随机种子、只用另一半用户训练，**只用来评估**，不参与任何训练。
- **Session RM（P1，给 IPA 用）**：item 级表征之后加一层 session 内 self-attention，照 V1 论文。

### 4.5 V1 对齐
- **ECPO（P0）**：
  - 每个 batch 取 1% 用户当 RL 用户。用 π_old 快照（每 500 步同步一次）做 trie 约束 beam search，取 G=128 个 item，P-Score 打分。
  - 组内标准化：A = (r − mean)/std。
  - 负 advantage 用 π'_old = max(sg(π_θ)/(1+ε+δ), π_old)，δ=0.1，ε=0.2；不加 KL。
  - 和 RSFT 同时训练：L = L_NTP + λ_RL · L_ECPO。
- **IPA / DPO（P1）**：
  - 在 session-wise 模型上，对 1% 样本 beam 出 N=128 个 session，session RM 选出最好和最差。
  - DPO 以上一轮模型为 reference；L = L_NTP + λ·L_DPO。跑 2 轮。

### 4.6 V2：Lazy Decoder-Only
- **Context processor**：每个 context token（d_in）经 Linear 投影到 d_context = S_kv·L_kv·G_kv·d_head，reshape 成 L_kv 组 K（S_kv=1 时 V=K），各组 RMSNorm。默认 L_kv=1、S_kv=1、G_kv=2。
- **Block**：pre-RMSNorm → lazy cross-attn（Q 来自 decoder，K/V 直接取共享组，层内没有 K/V 投影）→ causal self-attn（只在 [BOS, s1, s2] 这 3 个位置之间）→ FFN。
- **训练压缩**：同一伪请求的 5 个目标共享一次 context 投影。
- **尺寸**（scaling 用，宽深比参照 V2 表格）：
  | 名称 | d | 层 | 头 | 约参数 | lr |
  |---|---|---|---|---|---|
  | LZ-10M | 256 | 6 | 4 | 0.01B | 8e-4 |
  | LZ-30M | 384 | 8 | 6 | 0.03B | 6e-4 |
  | LZ-0.1B | 640 | 12 | 10 | 0.1B | 5e-4 |
  | LZ-0.3B | 1024 | 14 | 16 | 0.3B | 3e-4 |
  | LZ-1B | 1792 | 18 | 14 | 1B | 1.58e-4 |
  - 0.1B 和 1B 的 lr 取自 V2 Table 5，其余按趋势插值。
- **FLOPs 计数器**：`eval/flops.py` 按公式计算前向 FLOPs，再用 `torch.utils.flop_counter` 交叉验证。产出一张和 V2 Table 2 同结构的表。

### 4.7 V2 对齐：时长感知 reward shaping + GBPO（离线“传统链路样本”设定）
- **样本**：训练周的 feed 曝光（全部曝光，不止 RSFT 目标）。
- **Advantage**：
  - q_i 来自 §3.3 的因果分位；τ_B 是 batch 内 q 的 75% 分位。
  - A = +1：q > τ_B 且没点踩
  - A = −1：点踩
  - 其余 A = 0，过滤掉
- **数据稀疏的提醒**：`ur0.01` 里点踩约 11.9 万条（按全量比例 0.029% 估），负样本很少。可选的“弱负样本”（q ≤ 0.1 且 timespent < 2s）放 P2，并在 decisions 里标明这是偏离论文的做法。
- **GBPO loss**：L = −(1/|B|) Σ A_i · π_θ(o_i)/π'_old(o_i)，其中 π_old := sg(π_θ)。
  - **A ≥ 0**：π'_old = sg(π_θ)，梯度为 A·∇log π_θ，就是最大似然。
  - **A < 0**：π'_old = max(sg(π_θ), 1 − sg(π_θ))。π_θ < 0.5 时分母是 1 − π_θ，这一项的梯度为 ∇π_θ / (1 − π_θ) = ∇[−log(1 − π_θ)]，**正好等于 BCE 负类梯度**。这就是论文说的“梯度不超过 BCE 梯度”。
  - item 级 π = Π_l p(s_l | ·) 通常非常小，负样本梯度会接近 0。所以 E13 做一个 token 级变体：在每个 token 上分别套用同样的边界，看负样本是不是真的在起作用。
- **总 loss**：L = L_Gen + λ_RL · L_GBPO。λ_RL ∈ {0.05, 0.1, 0.3}。
- **对照组**（仿 Table 7）：只 SFT；+GBPO（日志反馈）；+ECPO（P-Score）；+混合（两个 advantage 相加后截断到 [−1, 1]）。

### 4.8 推理
- 3 步 trie 约束 beam search，beam=256。
- 生成的 SID 展开成 item，**过滤用户看过的 item**：VK 同一 user-item 只出现一次，说明平台不重复推荐。取 top-K。
- 合法率要报告，有 trie 应该是 100%；再报告一个不加 trie 的版本作对照，对应 Technical Report 的 format 问题。

---

## 5. 评估协议

- **测试样本**：测试周（week 25）里 feed 内的正目标（q≥0.75 或 like/share/bookmark），每个用户最多抽 10 个。context 取目标之前的全部事件，测试周里更早的事件也算，即流式评估。
- **检索指标**：HR@{10, 50, 200, 500}、NDCG@{10, 50, 200}。
- **曝光 GAUC**：对测试周全部 feed 曝光，用模型的 log π(item | ctx)（3 个 token 的 logprob 之和）打分，正例是 q≥0.75 或 like，负例是点踩或 q≤0.25，按用户算 AUC 再加权平均。**这是检验 reward shaping 和 GBPO 有没有用的主指标**，因为它只依赖日志，不依赖 RM。
- **judge RM 分**：生成的 top-50 item 的 judge P-Score，报 mean 和 max，仿 V1 论文 Table 1。
- **多样性**：top-50 的 item 覆盖率、作者熵、冷门 item（训练期曝光 < 10 次）占比。这对应 V2 自述的冷启动和聚集问题。
- **Baselines**（同一协议）：
  - Pop：上一周热度
  - SASRec：item ID
  - 双塔：从 KuaiRand 项目移植，带 logQ
  - “仅正反馈 SID 序列”的 enc-dec：相当于 TIGER 式输入，也对应 Technical Report 里特征 scaling 的基线
- **统计**：主结论至少 3 个 seed，报均值 ± 标准差，以及配对差值。
- **规矩**：测试集只能通过 `make final-eval` 跑，每次运行写进 `reports/final_eval_log.csv`。调参只看验证周。

---

## 6. 实验矩阵

| ID | 实验 | 级别 | 关键对比 | 产出 |
|---|---|---|---|---|
| E0 | 数据体检 | P0 | feed 识别、长度分布、截断比例 | `reports/data_audit.md` |
| E1 | Tokenizer 消融 | P0（RQ-VAE 为 P2） | 内容 / 协同 / 对齐 × RQ-Kmeans / balanced | 仿 Table 11 的表 |
| E2 | Baselines | P0 | Pop / SASRec / 双塔 | 基准行 |
| E3 | V1 point-wise SFT | P0 | ED-S；四路特征 vs 仅正反馈序列 | 主表 |
| E4 | V1 session-wise | P1 | point-wise vs session-wise | 主表附行 |
| E5 | MoE vs dense | P2 | 同激活参数 | 附表 |
| E6 | RM + judge RM | P0 | 各 tower AUC；RM 与 judge 的相关性 | RM 表 |
| E7 | ECPO | P0 | SFT vs +ECPO | judge 分、GAUC、HR |
| E8 | IPA / DPO | P1 | 第 0 / 1 / 2 轮 | 仿 V1 Table 1 |
| E9 | Lazy vs Enc-Dec | P0 | 同参数下的 loss、FLOPs、吞吐、HR | 仿 V2 Table 2 |
| E10 | context 长度 | P1 | lazy 在 277 vs ~1000 | 附表 |
| E11 | Scaling | P1 | LZ-10M → 1B，单 epoch | 曲线 + 拟合 E, A, α |
| E12 | Reward shaping + GBPO | P0 | SFT / +GBPO / +ECPO / 混合 | 仿 V2 Table 7 |
| E13 | GBPO π 粒度 | P2 | item 级 vs token 级 | 附表 |

验收标准用相对标准，不预设数字：
- E3 的 HR@200 要高于 SASRec，否则先排查 bug（§10）。
- E9 中 lazy 的 loss 和 enc-dec 相差 ≤ 0.02，同时 FLOPs 降一个数量级（V2 在 1B 上约为 Enc:Dec=1:2 配置的 1/11）。
- E12 中 GBPO 的曝光 GAUC 要高于只做 SFT，且 HR 不明显下降。

---

## 7. 算力：2 × H800 + vast.ai

### 7.1 预算估计（我的粗估，D5 实测吞吐后更新）
假设：H800 BF16 稠密峰值约 989 TFLOPS，小模型 MFU 按 20% 算，即约 2×10^14 FLOP/s。

| 任务 | 估算 | 单卡耗时 |
|---|---|---|
| ED-S 一次 run（2000 万目标，context 277） | 6 × 44M × 280 ≈ 7.4e10 FLOPs/样本 → 1.5e18 | 约 2 h |
| LZ-0.1B，2000 万目标 | 6 × 0.1B × 3 ≈ 1.8e9 FLOPs/样本 | 计算约 3 min，实际受采样速度限制，按 15–30 min 计 |
| LZ-1B，2000 万目标 / 全量约 1.4 亿 | 1.8e10 FLOPs/样本 | 约 0.5 h / 约 3.5 h |
| ECPO / IPA 的 beam 生成 | 1% 用户 × G=128 | 每次 run 额外加 30–50% |
| Tokenizer、RM、baselines | — | 合计 < 10 h |

两周合计约 60–100 卡时，含失败重跑；2 张卡两周理论可用 672 卡时。**算力有很大余量，瓶颈在人。**

### 7.2 对 vast.ai 的判断
- **价格**：2026 年 11 月中旬的挂牌价，H100 SXM 最低约 $1.73/h，中位约 $1.93/h；A100 SXM4 中位约 $0.84/h；RTX 4090 中位约 $0.50/h。按秒计费。
- **可中断实例**便宜一半以上，但随时可能被收回。
- **稳定性**看具体机器：有通过认证的数据中心机器，也有个人机器，两类差别很大。
- **隐性成本**：实例停机后存储照样收费。用完要先把产物拷走，再销毁实例。
- **结论**：H800 当主力，vast.ai 当保险，不用二选一。
  - H800 掉线超过半天，或者想并行跑 E1、E11 这类消融时，在 vast.ai 租 1–2 张**认证数据中心、按需（非可中断）**的 H100 或 A100。
  - 本项目模型最大 1B，数据约 4 GB 显存，**A100 80G 甚至 4090 就够跑 ≤0.3B 的消融**，性价比比 H100 高。
  - 预算上限定 $150，按中位价够约 80 小时 H100 或约 180 小时 A100。
- **不建议**：把主线全搬到 vast.ai 的可中断实例上。长 run 一中断，人还得盯着恢复，反而最耗你最紧缺的人工时间。

### 7.3 可迁移性要求（两边都能跑的前提）
- 环境：`uv` 加锁文件，再配一个 Dockerfile；`make setup` 一条命令装好。
- 产物：预处理数据、SID 表、checkpoint 推到私有 HF repo 或对象存储。两边都从那里拉，不从对方机器拷。
- checkpoint 每 15 分钟存一次，所有训练脚本都支持 `--resume auto`。
- 国内服务器：设 `HF_ENDPOINT=https://hf-mirror.com`，pip 用国内源；实验跟踪用 W&B offline 模式或本地 TensorBoard，之后再同步。

---

## 8. Repo 结构与 Agent 工作流

### 8.1 结构
```
onerec-repro/
├── AGENTS.md              # Codex 读；规则与不变量（下面 8.3）
├── CLAUDE.md              # Claude Code 读；首行 @AGENTS.md 引用同一份规则
├── plan.md                # 本文件
├── docs/decisions.md      # 偏离论文之处 + 原因
├── pyproject.toml / uv.lock / Dockerfile / Makefile
├── configs/{data,tokenizer,model,train,align,eval}/*.yaml
├── src/onerec/
│   ├── data/      download.py audit.py build_events.py labels.py splits.py gpu_store.py sampler.py
│   ├── tokenizer/ i2i_pairs.py align.py rq_kmeans.py balanced_kmeans.py rq_vae.py metrics.py trie.py
│   ├── models/    inputs.py encdec.py lazy_decoder.py moe.py reward_model.py baselines/{pop,sasrec,two_tower}.py
│   ├── train/     loop.py sft.py rm.py ecpo.py gbpo.py dpo_ipa.py ckpt.py
│   └── eval/      beam.py retrieval.py exposure_gauc.py judge.py diversity.py flops.py
├── scripts/       launch.sh sync_artifacts.sh final_eval.sh
├── tests/         (见 8.4)
└── reports/       data_audit.md results.md interview_notes.md figures/ runs.csv
```

### 8.2 分工
- **一个模块 = 一个分支 = 一个 agent**，用 git worktree 并行。
- **Claude Code**：主实现。负责多文件改动、跑训练脚本、看日志修 bug。
- **Codex**：先写测试，再审对方的 diff。审查时对照本文件对应小节和 §8.3 的不变量逐条核对。
- **交叉审查**：A 写的代码由 B 审，反过来也一样，避免同一个 agent 自己写自己审。
- **你本人必须亲自做、不能交给 agent 的四件事**：
  1. 数据划分和标签定义（§3）
  2. 评估协议（§5）
  3. 逐行读完所有 loss 和 mask：L_NTP、L_Gen、ECPO、GBPO、DPO、causal / cross mask
  4. 解释结果
- **合并门槛**：测试通过；交叉审查通过；你能用 90 秒口头讲清这个模块的设计决策和一个被否掉的替代方案。讲不清就不合并。

### 8.3 写进 AGENTS.md 的不变量
1. context 只能包含严格早于目标的事件；q 只能用之前周的分布。
2. 不得修改 `data/splits.py`、`eval/`、`configs/eval/`，除非 PR 标题带 `[EVAL-CHANGE]` 且得到人工批准。
3. 测试周只能通过 `scripts/final_eval.sh` 访问。
4. 每个新超参数都要写进 config，不允许硬编码。
5. 每处偏离论文都要在 `docs/decisions.md` 加一行。
6. 训练脚本必须支持 `--resume auto` 和 `--max-minutes`。
7. 不确定论文细节时，停下来问，不要猜。

### 8.4 测试清单（先于实现写好）
- `test_no_leakage`：随机抽 1 万个目标，检查 context 下标全部小于目标下标、正反馈通路没有未来事件、q 的来源周小于目标周。
- `test_sid_roundtrip`：item → sid → items 必须包含原 item；冲突率与 metrics 报告一致。
- `test_trie_beam`：beam 输出 100% 合法；beam=1 时结果和贪心一致。
- `test_causal_mask`：改动 decoder 后面的 token，前面位置的 logits 不变。
- `test_lazy_kv_index`：层到 KV 组的映射等于 ⌊l·L_kv/N_layer⌋；S_kv=1 时 V 和 K 是同一个张量。
- `test_loss_reduction`：L_NTP 是求和，L_Gen 是平均，两者在 3 个 token 上相差恰好 3 倍。
- `test_gbpo_grad`：A<0 时梯度等于 BCE 负类梯度（数值误差 < 1e-5）；A≥0 时等于 ∇log π。
- `test_ecpo_clip`：负 advantage 的比值被正确裁剪；正 advantage 和 PPO 一致。
- `test_quantile_causal`：在人为构造的序列上，手算的 q 和代码一致。
- `test_eval_determinism`：同一 checkpoint 评估两次，结果完全一致。

---

## 9. 14 天日程

每天的节奏：上午先看前一晚跑完的结果（30 min），白天和 agent 一起实现和审查（4–5 h），收工前启动夜间 run。

| 日期 | 主题 | 当天交付 | 验收 |
|---|---|---|---|
| **D1 12-14 周一** | 骨架 + 数据体检 | repo 骨架、AGENTS/CLAUDE.md、`make setup`；下载 ur0.01 + 元数据 + embedding；E0 | 确定 feed 的 place ID；item 数；测试周是否公开；duration=255 和 timespent≥duration 的比例 |
| **D2 12-15 周二** | 数据管线 | build_events、labels（因果 q）、splits、GPU store + 采样器；先写好 leakage / quantile 测试 | 测试通过；采样器 ≥ 5 万样本/s |
| **D3 12-16 周三** | Tokenizer | i2i 对、对齐 MLP、RQ-Kmeans 和 balanced、指标、trie；E1 夜跑 | 每层利用率 ≥ 0.95；冲突率已报告；表格和 Table 11 同结构 |
| **D4 12-17 周四** | 评估 + Baselines | beam、检索指标、曝光 GAUC、多样性；Pop / SASRec / 双塔（E2） | baseline 两个 seed 的差异 < 2%；评估确定性测试通过 |
| **D5 12-18 周五** | V1 SFT | inputs、ED-S、RSFT 训练、trie 推理（E3）；实测吞吐，更新 §7.1 | loss 正常下降；HR@200 高于 Pop；合法率 100% |
| **D6 12-19 周六** | V1 消融 | E3 四路特征 vs 仅正反馈；E1 最优 tokenizer 定稿；E4 session-wise（P1，夜跑） | 定下主线 tokenizer 和输入；**M1a：V1 SFT 完成** |
| **D7 12-20 周日** | 奖励模型 | P-Score RM + judge RM（E6）；session RM（P1） | 各 tower 验证 AUC；RM 与 judge 的 Spearman 相关已报告 |
| **D8 12-21 周一** | ECPO | ecpo.py + 测试；E7 | judge 分上升，同时 HR 和 GAUC 不崩；**M1：V1 完整** |
| **D9 12-22 周二** | V2 架构 | lazy_decoder.py、context processor、KV 共享、GQA、FLOPs 计数器；测试 | 形状和 mask 测试通过；FLOPs 和手算一致 |
| **D10 12-23 周三** | Lazy vs Enc-Dec | E9 同参数对比；E10 context 长度（P1） | 仿 V2 Table 2 的表 |
| **D11 12-24 周四** | Scaling | E11 五个尺寸，两张卡并行，夜跑 | 拟合出 E、A、α，曲线已出图 |
| **D12 12-25 周五** | GBPO | 时长感知 shaping、gbpo.py + 梯度测试；E12 四组对比 | GAUC 对比表；**M2：V2 完整** |
| **D13 12-26 周六** | 缓冲 | 主结论补跑 3 个 seed；时间够就做 E8 IPA 和 E13 | 主表全部带 ± 标准差 |
| **D14 12-27 周日** | 收尾 | `results.md`、图、`decisions.md`、`interview_notes.md`、README、简历条目；打 tag v0.1 | 别人 clone 下来能按 README 复现主表 |

### 9.1 砍范围的规则（提前定好，到时不纠结）
- **D4 结束时**数据、tokenizer、评估三样没齐：砍掉 E4、E5、E8、E10，E11 降到 3 个尺寸。
- **D8 结束时** V1 SFT 还没超过 SASRec：D9 整天排查（§10 清单），V2 只做 lazy SFT + GBPO，砍掉 scaling。
- **H800 掉线**：当天切到 vast.ai，按 §7.2 的规格租，不等。
- **D14 不允许被挤占**。没写成文档的结果，面试时等于没有。

---

## 10. 风险与对策

| 风险 | 征兆 | 对策 |
|---|---|---|
| 特征穿越 | 指标好得离谱；验证周和测试周差距大 | `test_no_leakage`；把 q 改成只用更早的周后重跑，对比结果 |
| feed 识别错误 | 正反馈率、时长分布和预期不符 | D1 人工确认；放宽 place 范围做一次敏感性检查 |
| 自评循环（RM 训练又打分） | RM 分大涨，GAUC 和 HR 不动或下降 | judge RM 只做评估；以日志指标为主 |
| beam 或 trie 有 bug | 合法率低于 100%；beam=1 和贪心结果不一致 | `test_trie_beam`；先在只有 50 个 item 的玩具数据上跑通 |
| loss 符号或归约写错 | RL 一开就崩；loss 量级不对 | 梯度单测；先单独跑 RL loss 过拟合一个小 batch |
| SID 冲突或码分布偏 | 利用率低；同一 SID 下 item 很多 | 加大 K；balanced 变体；报告冲突率 |
| GBPO 负样本没有效果 | 加不加负样本结果一样 | E13 token 级变体；必要时把弱负样本放进 P2 |
| 小数据上画 scaling 曲线 | 大模型 loss 不再下降 | 单 epoch 流式训练；如实报告“在约 1.4 亿样本下的饱和点” |
| 时间被吃掉 | D4 还没进入训练 | 按 §9.1 砍范围 |
| H800 不稳定 | run 被杀 | 每 15 分钟一个 checkpoint，`--resume auto`；vast.ai 备份 |

---

## 11. 面试与简历口径

### 11.1 简历写法（数字等结果出来再填，现在不编）
- 在 VK-LSVD（1000 万用户工业短视频数据，取 1% 用户子集，约 4 亿条曝光）上近似复现快手 OneRec V1/V2：RQ-Kmeans 语义 ID（协同对齐）、四路特征 encoder-decoder、P-Score 奖励模型 + ECPO；HR@200 相对 SASRec / 双塔 __%。
- 实现 V2 lazy decoder-only（KV 共享 + GQA），同参数下 FLOPs 降至 enc-dec 的 __，loss 相当；拟合 10M–1B 的 scaling 曲线（α=__）。
- 用时长感知 reward shaping + GBPO 做日志反馈对齐，曝光 GAUC +__；推导并验证了 GBPO 对负样本的梯度等价于 BCE 负类梯度。

措辞注意：写“近似复现”“在公开数据上”，不写“复现了 OneRec 的线上效果”。

### 11.2 必须能答的问题（写进 interview_notes）
1. 为什么用 RQ-Kmeans 而不是 RQ-VAE？（hourglass 现象；利用率和熵的对比；你自己的 E1 数字）
2. 为什么要做 lazy decoder？（V1 有 97.66% 的 FLOPs 花在 context 上；KV 共享和 GQA 对 loss 几乎没影响）
3. 为什么 GBPO 不用 PPO 式裁剪？（负样本梯度 ∝ 1/π，比值为 1 时照样会爆；GBPO 的负样本梯度等于 BCE 梯度，推导要能当场写出来）
4. 为什么要按时长分桶算分位？（长视频天然播放时长长，直接用时长当奖励会偏向长视频）
5. 哪些没复现、为什么？（多模态 tokenizer、on-policy、线上指标、规模）
6. 离线评估的偏差在哪？（只能判断曝光过的 item；RM 评分的循环问题；你怎么用 judge RM 和 GAUC 缓解）
7. point-wise 和 session-wise 的取舍？（Technical Report 为什么改回 point-wise；你的 E4 结果）

### 11.3 和研究课题的衔接（两周后）
- P-Score RM 本身就是多任务模型。“任务专属容量放在 embedding 层还是 expert 层”这个问题可以直接在 RM 上做，再看 RM 的负迁移会不会传导到对齐效果。
- 生成式检索和单向量双塔在同一数据上的对比（E2 vs E3），可以引出“单向量 embedding 表达能力瓶颈”这类研究问题。
- on-policy 闭环（KuaiRec 小矩阵 / KuaiSim）、GBPO 负样本粒度、冷启动和多样性退化，都是可以独立成题的方向。

---

## 12. 参考资料
- OneRec V1：https://arxiv.org/abs/2502.18965
- OneRec Technical Report：https://arxiv.org/abs/2506.13695
- OneRec-V2：https://arxiv.org/abs/2508.20900
- OpenOneRec（LLM 路线，PyTorch + VeRL，含 RecIF-Bench）：https://github.com/Kuaishou-OneRec/OpenOneRec ；报告 https://arxiv.org/abs/2512.24762
- MiniOneRec（SID 构造 + SFT + RL 的开源框架，可参考约束解码写法）：https://github.com/AkaliKong/MiniOneRec
- VK-LSVD：https://huggingface.co/datasets/deepvk/VK-LSVD ；论文 https://arxiv.org/abs/2602.04567
- vast.ai 计费说明：https://docs.vast.ai/documentation/instances/pricing

> 阅读说明：三篇论文通过 arXiv HTML 全文分段提取阅读。标注“未披露”的参数是原文中没有给出的。§2 中的数字已对照提取文本核对；正式写报告前，建议对照 PDF 再核一遍 Table 1 / 2 / 5 / 6 / 7 / 11。
