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

BYTES_PER_EVENT = 4 + 1 + 1 + 1 + 1 + 4 + 4 + 1  # item/ts/flags/place/week/req/q/is_pos


class EventStore:
    """事件流 + 标签的 device 常驻副本。

    采样返回的是**下标**，不是 embedding：下标能直接断言「严格早于目标」，
    这正是 `test_no_leakage` 要钉的东西。
    """

    def __init__(self, events, labels, *, config, device=None, targets=None):
        self.config = config
        self.device = torch.device(device or config.device)
        self.events = events
        self.labels = labels

        if targets is None:
            targets = np.flatnonzero(labels.is_sft_target)
        if len(targets) == 0:
            raise ValueError("没有可用的目标样本，检查 sft_threshold 与 q 的缺失率")

        self._check_capacity(len(events))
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

    def _to(self, array, dtype):
        return torch.as_tensor(np.ascontiguousarray(array)).to(
            device=self.device, dtype=dtype
        )

    def _check_capacity(self, n_events):
        """显存不足时报错并给出数字，不静默降级到 CPU（设计文档 §5）。"""
        if self.device.type != "cuda":
            return
        required = n_events * BYTES_PER_EVENT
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
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.config.seed if seed is None else seed)
        pick = torch.randint(
            len(self.targets), (size,), generator=generator, device=self.device
        )
        target = self.targets[pick]
        user = self.user_of(target)
        start = self.user_ptr[user]

        short_idx, short_mask = self._window(target, start, self.config.ctx_short)

        # 正反馈：searchsorted 给出「严格早于目标的正反馈条数」，
        # 再按用户区间起点截断，取最近的 ctx_positive 条。
        upto = torch.searchsorted(self.pos_idx, target)
        lower = self.pos_ptr[user]
        slot, pos_mask = self._window(upto, lower, self.config.ctx_positive)
        pos_idx = self.pos_idx[slot]
        pos_idx = torch.where(pos_mask.bool(), pos_idx, start.unsqueeze(1))

        return {
            "target": target,
            "user": user,
            "short_idx": short_idx,
            "short_mask": short_mask,
            "pos_idx": pos_idx,
            "pos_mask": pos_mask,
        }

    def _window(self, end, start, length):
        """取 [end - length, end) 这一段，并按 start 截断。

        end 是开区间右端（目标自己的位置），所以这里取到的一定严格早于目标——
        不变量 1 落在这一行上。
        """
        offsets = torch.arange(length, 0, -1, device=self.device)
        index = end.unsqueeze(1) - offsets
        mask = (index >= start.unsqueeze(1)).to(torch.uint8)
        return torch.where(mask.bool(), index, start.unsqueeze(1)), mask
