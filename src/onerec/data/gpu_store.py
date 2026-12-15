"""常驻 device 的事件存储与 context 采样器。

设计见 `docs/d2-data-pipeline.md` §4.4。plan §3.6 的要点：整份数据常驻显存，
用 `searchsorted` + `gather` 在卡上拼 context，不走 DataLoader。这样吞吐不会
卡在 CPU 上，而且 context 构造只有这一处代码，穿越只需要在一个地方测。

三条通路（plan §3.5）：static 1 个位置、short 最近 `ctx_short` 条（任何 place）、
positive 最近 `ctx_positive` 条正反馈，合计 1 + 20 + 256 = 277 个位置。
static 由 §4.2 的输入层按 user_id 取，本模块只给出两条序列通路的下标和掩码。
"""

from __future__ import annotations

import numpy as np
import torch

from onerec.data.splits import target_weeks

BYTES_PER_EVENT = 4 + 1 + 1 + 1 + 1 + 4 + 4  # item/ts/flags/place/week/request/q


def estimate_bytes(events, labels, targets):
    """分配之前估算常驻 device 的字节数，纯 numpy，不碰 device。

    按事件数估算会漏掉三个随规模增长的数组：user_ptr（按原始 user_id 索引，
    全量约 80 MB）、pos_idx 和 targets（都是 int64）。设计文档 §5 承诺报错时
    给出数字，那个数字就不能是偏小的。
    """
    pointers = events.user_ptr.nbytes * 2  # user_ptr 与等长的 pos_ptr
    return (
        len(events) * BYTES_PER_EVENT
        + pointers
        + int(labels.is_pos.sum()) * 8
        + len(targets) * 8
    )


def check_targets(targets, events, stage, allowed, config):
    """校验调用方自己给的目标池。

    stage 只过滤自动生成的池，自定义 targets 原先直接绕过周隔离——
    train 阶段能抽到历史周和验证周，val 阶段能抽到训练周。这个口子比默认池
    那个更隐蔽，因为它看起来像是「我知道自己在做什么」的逃生舱。
    """
    targets = np.asarray(targets)
    if targets.ndim != 1 or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("targets 必须是一维整数下标数组")
    if len(targets) and (targets.min() < 0 or targets.max() >= len(events)):
        raise ValueError(
            f"targets 下标越界：合法范围 0–{len(events) - 1}，"
            f"收到 {int(targets.min())}–{int(targets.max())}"
        )
    weeks = events.week[targets]
    outside = np.unique(weeks[~np.isin(weeks, allowed)])
    if len(outside):
        raise ValueError(
            f"阶段 {stage!r} 的目标只能落在 week {allowed} 内，"
            f"但 targets 里有 week {outside.tolist()}"
        )
    off_feed = np.unique(
        events.place[targets][events.place[targets] != config.feed_place]
    )
    if len(off_feed):
        raise ValueError(
            f"目标必须在 feed（place={config.feed_place}）内，"
            f"但 targets 里有 place {off_feed.tolist()}"
        )
    return targets


class EventStore:
    """事件流 + 标签的 device 常驻副本。

    采样返回的是**下标**，不是 embedding：下标能直接断言「严格早于目标」，
    这正是 `test_no_leakage` 要钉的东西。
    """

    def __init__(self, events, labels, *, config, stage, device=None, targets=None):
        """stage 必填（"train" / "val"），不给默认值。

        目标池必须按阶段限定在 `splits.target_weeks(stage)` 内：历史周
        （plan §3.2 的 week 00–01）和验证周都不能进训练池。漏掉这一步不会报错，
        只会让验证指标比真实水平好看——所以这里宁可让漏传变成 TypeError。
        """
        self.config = config
        self.stage = stage
        self.device = torch.device(device or config.device)
        self.events = events
        self.labels = labels
        allowed = target_weeks(stage)  # 未知阶段在这里就报错

        if targets is None:
            in_stage = np.isin(
                events.week, np.asarray(allowed, dtype=events.week.dtype)
            )
            targets = np.flatnonzero(labels.is_sft_target & in_stage)
        else:
            targets = check_targets(targets, events, stage, allowed, config)
        if len(targets) == 0:
            raise ValueError(
                f"阶段 {stage!r} 没有可用的目标样本：目标周 {allowed} 内没有"
                "命中 sft_threshold 的曝光，检查周范围与 q 的缺失率"
            )

        # 显存检查必须在分配之前：等 11 个张量都 to(device) 完再比较，
        # 不足时先触发的是 OOM，而刚好装得下时又会拿「总需求」和「分配后的剩余」
        # 比较而误报。所以先用 CPU 端数组估算。
        self._check_capacity(estimate_bytes(events, labels, targets))

        to = self._to
        self.user_ptr = to(events.user_ptr, torch.int64)
        self.item_idx = to(events.item_idx, torch.int32)
        self.timespent = to(events.timespent, torch.uint8)
        self.flags = to(events.flags, torch.uint8)
        self.place = to(events.place, torch.uint8)
        self.week = to(events.week, torch.uint8)
        self.request_idx = to(events.request_idx, torch.int32)
        self.q = to(np.nan_to_num(labels.q, nan=-1.0), torch.float32)
        self.targets = to(targets, torch.int64)

        # 正反馈通路的 CSR。pos_idx 全局升序，且事件流按用户排序，
        # 所以每个用户的正反馈在 pos_idx 里天然连续。
        pos_idx = np.flatnonzero(labels.is_pos)
        self.pos_idx = to(pos_idx, torch.int64)
        self.pos_ptr = to(np.searchsorted(pos_idx, events.user_ptr), torch.int64)

        # 采样流是实例状态：连续 sample() 必须往前推进，否则每次拿到的是同一批。
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(config.seed)

    def _to(self, array, dtype):
        return torch.as_tensor(np.ascontiguousarray(array)).to(
            device=self.device, dtype=dtype
        )

    def required_bytes(self):
        """已分配张量的实际字节数，用于诊断与对账。

        构造时用的是 `estimate_bytes`，它在分配之前就能算出同一个数字。
        """
        return len(self.events) * BYTES_PER_EVENT + sum(
            tensor.element_size() * tensor.nelement()
            for tensor in (self.user_ptr, self.pos_ptr, self.pos_idx, self.targets)
        )

    def _check_capacity(self, required):
        """显存不足时报错并给出数字，不静默降级到 CPU（设计文档 §5）。"""
        if self.device.type != "cuda":
            return
        free, _ = torch.cuda.mem_get_info(self.device)
        if required > free:
            raise RuntimeError(
                f"显存不足：事件流需要约 {required / 2**30:.1f} GiB，"
                f"{self.device} 可用 {free / 2**30:.1f} GiB"
            )

    def user_of(self, index):
        return torch.searchsorted(self.user_ptr, index, right=True) - 1

    def sample(self, size, *, seed=None):
        """抽 `size` 个目标并拼出两条序列通路的下标。

        返回的张量：target [B]、user [B]、short_idx / short_mask [B, ctx_short]、
        pos_idx / pos_mask [B, ctx_positive]。掩码为 0 的位置其下标已被钳到
        区间起点，不可使用。
        """
        if seed is not None:
            self.generator.manual_seed(seed)
        pick = torch.randint(
            len(self.targets), (size,), generator=self.generator, device=self.device
        )
        target = self.targets[pick]
        user = self.user_of(target)
        start = self.user_ptr[user]

        short_slot, short_mask = self._window(target, start, self.config.ctx_short)
        short_idx = torch.where(short_mask.bool(), short_slot, start.unsqueeze(1))

        # 正反馈：searchsorted 给出「严格早于目标的正反馈条数」，
        # 再按用户区间起点截断，取最近的 ctx_positive 条。
        upto = torch.searchsorted(self.pos_idx, target)
        lower = self.pos_ptr[user]
        slot, pos_mask = self._window(upto, lower, self.config.ctx_positive)
        # 先钳到合法下标再 gather。没有正反馈的用户，其空区间起点等于
        # len(pos_idx)，先 gather 再上掩码会越界——而且只在末尾用户身上出现，
        # 小样本上看不见。
        safe = slot.clamp(min=0, max=max(len(self.pos_idx) - 1, 0))
        gathered = self.pos_idx[safe] if len(self.pos_idx) else torch.zeros_like(safe)
        pos_idx = torch.where(pos_mask.bool(), gathered, start.unsqueeze(1))

        return {
            "target": target,
            "user": user,
            "short_idx": short_idx,
            "short_mask": short_mask,
            "pos_idx": pos_idx,
            "pos_mask": pos_mask,
        }

    def _window(self, end, start, length):
        """取 [end - length, end) 这一段，并给出「落在 start 之后」的掩码。

        end 是开区间右端（目标自己的位置），所以取到的一定严格早于目标——
        不变量 1 落在这一行上。返回的下标尚未钳到合法范围，由调用方按各自的
        数组长度处理。
        """
        offsets = torch.arange(length, 0, -1, device=self.device)
        index = end.unsqueeze(1) - offsets
        mask = (index >= start.unsqueeze(1)).to(torch.uint8)
        return index, mask

    def state_dict(self):
        """采样流的状态，供 checkpoint 保存（不变量 6 的 --resume auto）。"""
        return {"stage": self.stage, "generator": self.generator.get_state()}

    def load_state_dict(self, state):
        """恢复采样流。阶段不一致时报错，避免拿验证池续训练。"""
        if state["stage"] != self.stage:
            raise ValueError(
                f"checkpoint 的阶段是 {state['stage']!r}，当前是 {self.stage!r}"
            )
        self.generator.set_state(state["generator"])
