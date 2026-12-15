"""把按周切分的 parquet 变成按 (user, 时间) 排序的 CSR 事件流。

设计见 `docs/d2-data-pipeline.md` §4.1。两条最容易写错、也最要命的约束：

1. **行号必须在任何 `filter` 之前取。** 数据没有时间戳（D1 核实 schema 只有 12 列），
   「周内按行递增」是唯一的时间信号，一旦在读取过程中丢掉就无法从数据本身恢复。
2. **事件流保留全部版面。** `plan` §3.5 的 short 通路写明「任何 place 都算」，
   只留 feed 会把它悄悄缩成 feed 内历史。feed 过滤只作用在目标选取和正反馈通路。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp

import numpy as np
import polars as pl

from onerec.data.splits import assert_week_allowed, readable_weeks, week_directory

# 位序固定并写进 manifest，下游按名字取位，不按字面顺序猜。
FLAG_BITS = ("like", "dislike", "share", "bookmark", "click_on_author", "open_comments")
ARRAYS = (
    "user_ptr",
    "user_id",
    "item_idx",
    "item_id",
    "timespent",
    "flags",
    "place",
    "week",
    "request_idx",
)
MANIFEST = "manifest.json"


@dataclass(frozen=True)
class Events:
    """事件流。所有数组按 (user, week, 原始行号) 排序，下标即时间序。

    user_ptr: [max_user_id + 2]，用户 u 的事件区间是 [user_ptr[u], user_ptr[u+1])。
        直接用原始 user_id 索引，不另设稠密映射，这样「某个事件属于谁」
        就是一次 searchsorted，和 item 元数据的 join 也不用绕。
    item_idx: [N_event] 稠密 item 下标；item_id[item_idx[i]] 是原始 item_id。
    flags: [N_event] FLAG_BITS 的位图。
    request_idx: [N_event] 伪 session 编号，非 feed 行为 -1。
    """

    user_ptr: np.ndarray
    user_id: np.ndarray
    item_idx: np.ndarray
    item_id: np.ndarray
    timespent: np.ndarray
    flags: np.ndarray
    place: np.ndarray
    week: np.ndarray
    request_idx: np.ndarray
    manifest: dict

    def __len__(self):
        return len(self.item_idx)

    def user_of(self, index):
        """事件下标 → 原始 user_id。空区间不会被命中，所以 searchsorted 是安全的。"""
        return np.searchsorted(self.user_ptr, index, side="right") - 1


def week_paths(root, subset, weeks=None):
    """可读周的文件路径，按周升序。测试周不在其中（splits 会直接拒绝）。

    weeks 给定时只取其中的周，用于小样本验证与 scaling 实验；它会进入
    产物指纹，所以小样本产物不会被当成全量产物复用。
    """
    base = Path(root) / "subsamples" / subset
    requested = readable_weeks() if weeks is None else sorted(weeks)
    paths, missing = {}, []
    for week in requested:
        assert_week_allowed(week)
        path = base / week_directory(week) / f"week_{week:02d}.parquet"
        if path.exists():
            paths[week] = path
        else:
            missing.append(f"week_{week:02d}")
    if missing:
        # 缺周一律报错，默认全扫也不例外。缺周会让滚动分位用上不完整的历史，
        # 而预处理照常跑完、产物照常能加载——迁到云机下载不全时这是最容易中的
        # 一枪。要跑子集就显式给 weeks，让「少读哪几周」成为一个声明而不是意外。
        scope = "显式指定的周" if weeks is not None else "预期的全部周"
        raise ValueError(
            f"{base}: {scope}缺失 {missing}，拒绝用不完整的历史产出事件流；"
            "只跑子集请显式传 weeks"
        )
    return paths


def scan_week(path, week):
    """读一周。`with_row_index` 在任何过滤之前——这是本模块第一条红线。

    只投影事件流需要的列：platform / agent 不进 CSR（plan §3.6），
    早一点丢掉能省下排序时的内存。
    """
    return (
        pl.scan_parquet(path)
        .with_row_index("row")
        .select(
            "row",
            pl.col("user_id").cast(pl.UInt32),
            pl.col("item_id").cast(pl.UInt32),
            pl.col("place").cast(pl.UInt8),
            pl.col("timespent").cast(pl.UInt8),
            *(pl.col(name).cast(pl.Boolean) for name in FLAG_BITS),
            pl.lit(week, dtype=pl.UInt8).alias("week"),
        )
    )


def fingerprint_inputs(paths, config):
    """产物指纹：输入文件（名字 + 字节数）加上影响产物的配置字段。"""
    inputs = [[path.name, path.stat().st_size] for path in paths.values()]
    return {
        "config": config.fingerprint(),
        "inputs": inputs,
    }


def assign_requests(frame, config):
    """伪 session 编号（plan §3.4）。

    同一用户在 feed 内按时间序每连续 `request_size` 条曝光编为一个请求，
    请求不跨周（ASSUMPTION，见 docs/decisions.md 2026-12-15）。
    非 feed 行不占序号、编号为 -1。
    """
    feed = pl.col("place") == config.feed_place
    ranked = frame.with_columns(
        ((feed.cum_sum().over("user_id", "week") - 1) // config.request_size).alias(
            "group"
        )
    )
    key = pl.struct("user_id", "week", "group")
    requests = (
        ranked.filter(feed)
        .with_columns(
            ((key != key.shift(1)).fill_null(True))
            .cum_sum()
            .cast(pl.Int64)
            .alias("request_idx")
        )
        .select("position", "request_idx")
    )
    return (
        ranked.join(requests, on="position", how="left")
        .with_columns(
            (pl.col("request_idx").fill_null(0) - 1).cast(pl.Int32).alias("request_idx")
        )
        .drop("group")
    )


def build_events(root, subset, output, *, config, weeks=None):
    """产出事件流。已有产物指纹一致时直接复用，不一致时拒绝而不是覆盖。

    返回 manifest（dict）。中断不会留下半份产物：先写临时目录，再原子 rename。
    """
    output = Path(output)
    paths = week_paths(root, subset, weeks)
    if not paths:
        raise ValueError(f"{root}: 没有可读的周文件")
    expected = fingerprint_inputs(paths, config)

    existing = output / MANIFEST
    if existing.exists():
        manifest = json.loads(existing.read_text())
        if manifest.get("fingerprint") == expected:
            return manifest | {"reused": True}
        raise ValueError(
            f"{output}: 产物指纹与当前输入/配置不一致，请先删除目录重建；"
            f"已有 {manifest.get('fingerprint')}，当前 {expected}"
        )

    frames = [scan_week(path, week) for week, path in paths.items()]
    frame = (
        pl.concat(frames)
        .sort("user_id", "week", "row")
        .with_row_index("position")
        .collect(engine="streaming")
    )
    frame = assign_requests(frame.lazy(), config).collect(engine="streaming")

    users = frame["user_id"].to_numpy()
    codes = frame["item_id"].unique(maintain_order=False).sort()
    item_id = codes.to_numpy().astype(np.uint32)
    item_idx = np.searchsorted(item_id, frame["item_id"].to_numpy()).astype(np.int32)

    flags = np.zeros(len(frame), dtype=np.uint8)
    for bit, name in enumerate(FLAG_BITS):
        flags |= frame[name].to_numpy().astype(np.uint8) << bit

    # user_ptr 直接按原始 user_id 索引；bincount 的长度取 max_id + 2，
    # 这样 user_ptr[u + 1] 对最大的 u 也有定义。
    counts = np.bincount(users, minlength=int(users.max()) + 1)
    user_ptr = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=user_ptr[1:])

    arrays = {
        "user_ptr": user_ptr,
        "user_id": np.flatnonzero(counts).astype(np.uint32),
        "item_idx": item_idx,
        "item_id": item_id,
        "timespent": frame["timespent"].to_numpy().astype(np.uint8),
        "flags": flags,
        "place": frame["place"].to_numpy().astype(np.uint8),
        "week": frame["week"].to_numpy().astype(np.uint8),
        "request_idx": frame["request_idx"].to_numpy().astype(np.int32),
    }

    feed = arrays["place"] == config.feed_place
    requests, sizes = np.unique(arrays["request_idx"][feed], return_counts=True)
    manifest = {
        "fingerprint": expected,
        "subset": subset,
        "config": config.as_dict(),
        "flag_bits": list(FLAG_BITS),
        "weeks_read": [path.stem for path in paths.values()],
        "rows_total": len(frame),
        "rows_feed": int(feed.sum()),
        "users": len(arrays["user_id"]),
        "items": len(item_id),
        "requests": len(requests),
        "short_requests": int((sizes < config.request_size).sum()),
        "reused": False,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".events-", dir=output.parent))
    try:
        for name, array in arrays.items():
            np.save(staging / f"{name}.npy", array)
        (staging / MANIFEST).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )
        # 原子 rename：中断只会留下临时目录，目标目录要么不存在、要么是完整的一份。
        os.replace(staging, output)
    finally:
        rmtree(staging, ignore_errors=True)
    return manifest


def load_events(path):
    """读回事件流。manifest 缺失即视为产物不完整。"""
    path = Path(path)
    manifest = json.loads((path / MANIFEST).read_text())
    arrays = {name: np.load(path / f"{name}.npy") for name in ARRAYS}
    return Events(**arrays, manifest=manifest)
