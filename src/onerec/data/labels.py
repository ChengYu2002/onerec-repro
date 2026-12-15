"""因果标签：时长桶、按周滚动的分位 q、正反馈与 SFT 目标。

设计见 `docs/d2-data-pipeline.md` §4.2。q 是整条管线里被复用最多、也最容易
悄悄算错的量：它同时支撑 SFT 目标、encoder 正反馈通路、曝光 GAUC 的正负例
划分和 V2 的时长感知 reward shaping。算错不会抛异常，所以这里的每一条规则
都在 `tests/test_data_pipeline.py` 里有手算对拍。

三条规则，都写进了 docs/decisions.md：

- q 的经验分布只用 feed 内、**严格更早的周**的历史；
- 历史少于 `min_history` 条记为缺失（NaN），不当成 0；
- `timespent == censor_value` 是 uint8 封顶而非真实时长，置 censored 位，
  q 取 P(T < censor_value) 作为下界。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from onerec.data.build_events import FLAG_BITS

NO_BUCKET = -1
NO_WEEK = -1
TIMESPENT_VALUES = 256


@dataclass(frozen=True)
class Labels:
    """与事件流等长的标签数组。

    q: [N_event] float32，缺失为 NaN。非 feed 行一律 NaN（它们不作目标）。
    q_source_week: [N_event] int16，算 q 时用到的最近一周；无历史为 -1。
    """

    q: np.ndarray
    q_source_week: np.ndarray
    censored: np.ndarray
    bucket: np.ndarray
    is_pos: np.ndarray
    is_sft_target: np.ndarray
    stats: dict


def read_durations(root, item_id):
    """item 元数据里的 duration，按事件流的稠密 item 下标排列。0 表示缺失。"""
    path = Path(root) / "metadata" / "items_metadata.parquet"
    # 用 semi join 而不是 is_in：元数据有 1962 万行，而我们只关心出现过的 item。
    wanted = pl.LazyFrame({"item_id": pl.Series(item_id, dtype=pl.UInt32)})
    table = (
        pl.scan_parquet(path)
        .select(pl.col("item_id").cast(pl.UInt32), pl.col("duration").cast(pl.UInt16))
        .join(wanted, on="item_id", how="semi")
        .collect(engine="streaming")
    )
    durations = np.zeros(len(item_id), dtype=np.uint16)
    index = np.searchsorted(item_id, table["item_id"].to_numpy())
    durations[index] = table["duration"].to_numpy()
    return durations


def duration_buckets(durations, base):
    """b = ⌊log_base(duration + 1e-6)⌋（plan §3.3）。无 duration 的记 NO_BUCKET。"""
    buckets = np.full(len(durations), NO_BUCKET, dtype=np.int16)
    known = durations > 0
    buckets[known] = np.floor(np.log(durations[known] + 1e-6) / np.log(base)).astype(
        np.int16
    )
    return buckets


def group_quantiles(weeks, timespent, effective, min_history):
    """一个 (user, bucket) 组内的因果分位。

    weeks / timespent / effective 都按时间升序。effective 是算分位时实际使用的
    时长（右删失的行取 censor_value - 1），timespent 是进入历史分布的原值。

    返回 (q, source_week)：q 为 NaN 表示历史不足 min_history 条。
    """
    present, week_index = np.unique(weeks, return_inverse=True)
    counts = np.zeros((len(present), TIMESPENT_VALUES), dtype=np.int64)
    np.add.at(counts, (week_index, timespent), 1)

    # 先沿周做「不含本周」的前缀和，再沿时长做前缀和：
    # earlier[w, t] = 第 w 周之前、时长 ≤ t 的条数。
    earlier = np.zeros_like(counts)
    np.cumsum(counts[:-1], axis=0, out=earlier[1:])
    np.cumsum(earlier, axis=1, out=earlier)

    total = earlier[:, -1]
    usable = total >= min_history
    q = np.full(len(weeks), np.nan, dtype=np.float32)
    rows = np.flatnonzero(usable[week_index])
    if len(rows):
        index = week_index[rows]
        q[rows] = earlier[index, effective[rows]] / total[index]

    source = np.full(len(weeks), NO_WEEK, dtype=np.int16)
    has_earlier = week_index > 0
    source[has_earlier] = present[week_index[has_earlier] - 1]
    return q, source


def compute_labels(events, root, *, config):
    """算出与事件流等长的标签。root 指向数据集目录（需要 item 元数据里的 duration）。"""
    durations = read_durations(root, events.item_id)
    bucket = duration_buckets(durations, config.bucket_log_base)[events.item_idx]

    timespent = events.timespent.astype(np.int64)
    censored = events.timespent >= config.censor_value
    effective = np.where(censored, config.censor_value - 1, timespent)

    feed = events.place == config.feed_place
    q = np.full(len(events), np.nan, dtype=np.float32)
    source = np.full(len(events), NO_WEEK, dtype=np.int16)

    # 只有 feed 内、能分桶的行参与 q：分布按 (user, bucket) 切开，
    # 组内再按周滚动。组的内存是 O(周数 × 256)，与数据总量无关。
    eligible = feed & (bucket != NO_BUCKET)
    order = np.flatnonzero(eligible)
    if len(order):
        # 事件流按 (user, week) 排序，所以同一用户的桶在时间序上是交错的。
        # 先按 (user, bucket) 重排把每个组聚齐，组内按 week 升序（lexsort 的
        # 第一个键最次要）。不这样做，分组会被切成碎片、历史严重缺失：
        # 实测会让 feed 内 99.99% 的 q 变成缺失。
        order = order[
            np.lexsort((events.week[order], bucket[order], events.user_of(order)))
        ]
        users = events.user_of(order)
        keys = np.stack([users, bucket[order]])
        boundaries = np.flatnonzero(np.any(keys[:, 1:] != keys[:, :-1], axis=0))
        for group in np.split(order, boundaries + 1):
            group_q, group_source = group_quantiles(
                events.week[group],
                timespent[group],
                effective[group],
                config.min_history,
            )
            q[group] = group_q
            source[group] = group_source

    like, dislike, share, bookmark, click, _ = (
        (events.flags >> bit) & 1 for bit, _ in enumerate(FLAG_BITS)
    )
    explicit = (like | share | bookmark | click).astype(bool)
    disliked = dislike.astype(bool)
    with np.errstate(invalid="ignore"):
        is_pos = feed & ~disliked & (explicit | (q >= config.pos_threshold))
        is_sft_target = feed & ~disliked & (q >= config.sft_threshold)

    stats = {
        "rows": len(events),
        "rows_feed": int(feed.sum()),
        "no_duration": int((feed & (bucket == NO_BUCKET)).sum()),
        "q_missing": int(np.isnan(q).sum()),
        "q_missing_feed": int((feed & np.isnan(q)).sum()),
        "censored": int(censored.sum()),
        "is_pos": int(is_pos.sum()),
        "is_sft_target": int(is_sft_target.sum()),
    }
    return Labels(
        q=q,
        q_source_week=source,
        censored=censored,
        bucket=bucket,
        is_pos=is_pos,
        is_sft_target=is_sft_target,
        stats=stats,
    )
