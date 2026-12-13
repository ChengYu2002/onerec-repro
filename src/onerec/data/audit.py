"""Compute descriptive VK-LSVD statistics from local weekly parquet files."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
import polars as pl
import yaml

DIMENSIONS = ("place", "platform", "agent")
FEEDBACK = ("like", "dislike", "share", "open_comments")
IDS = ("user_id", "item_id")
SECONDS = ("timespent", "duration")
COUNTS = ("rows", *FEEDBACK)
QUANTILES = (0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1)
PUBLISHED_WEEKS = range(26)
PROTECTED_WEEK = 25
MISSING = "—"


def collect(frame):
    return frame.collect(engine="streaming")


def describe_parquet(path):
    if not path.is_file():
        return None, MISSING, "缺失"
    scan = pl.scan_parquet(path)
    fields = ", ".join(
        f"{name}: {dtype}" for name, dtype in scan.collect_schema().items()
    )
    return scan, collect(scan.select(pl.len())).item(), fields


def describe_embeddings(path):
    if not path.is_file():
        return None, MISSING, "缺失"
    with ZipFile(path) as archive, archive.open("embedding.npy") as field:
        version = np.lib.format.read_magic(field)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(field)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(field)
        else:
            raise ValueError(f"{path.name}: 不支持的 NPY header {version}")
    with np.load(path, allow_pickle=False) as arrays:
        ids = arrays["item_id"]
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(shape) != 2
        or shape[0] != len(ids)
    ):
        raise ValueError(f"{path.name}: item_id 与 embedding 的形状不匹配")
    if dtype.kind != "f":
        raise ValueError(f"{path.name}: embedding 必须是浮点数组")
    fields = f"item_id: {ids.dtype}, embedding: {dtype}[{shape[1]}]"
    return pl.Series("item_id", ids).cast(pl.UInt32), len(ids), fields


def weekly_scan(path):
    return pl.scan_parquet(path).select(
        *(pl.col(name).cast(pl.UInt32) for name in IDS),
        *(pl.col(name).cast(pl.UInt8) for name in (*DIMENSIONS, "timespent")),
        *(pl.col(name).cast(pl.Boolean) for name in FEEDBACK),
    )


def summarize_week(path, durations, work, pair_buckets):
    events = weekly_scan(path)
    if collect(events.select(pl.any_horizontal(pl.all().is_null()).any())).item():
        raise ValueError(f"{path.name}: 交互统计字段含空值")

    users = collect(
        events.group_by("user_id").agg(
            pl.len().cast(pl.UInt64).alias("rows"),
            pl.col("dislike").cast(pl.UInt64).sum(),
        )
    )
    items = collect(events.select("item_id").unique())

    bucket = (pl.col("user_id") % pair_buckets).alias("bucket")
    events.select(*IDS, bucket).sink_parquet(
        pl.PartitionBy(work / "pairs" / path.stem, key="bucket", include_key=False),
        engine="streaming",
        mkdir=True,
        maintain_order=False,
    )
    if durations is None:
        joined = events.with_columns(pl.lit(None, dtype=pl.UInt8).alias("duration"))
    else:
        joined = events.join(durations.lazy(), on="item_id", how="left")

    histogram = work / f"{path.stem}.parquet"
    joined.group_by(*DIMENSIONS, *SECONDS).agg(
        pl.len().cast(pl.UInt64).alias("rows"),
        *(pl.col(name).cast(pl.UInt64).sum() for name in FEEDBACK),
    ).sink_parquet(histogram, engine="streaming", maintain_order=False)
    return users, items, histogram


def count_duplicate_pairs(work, expected_rows):
    partitions = {}
    for path in sorted((work / "pairs").glob("*/bucket=*/*.parquet")):
        partitions.setdefault(path.parent.name, []).append(path)

    duplicates = excess = scanned = 0
    for paths in partitions.values():
        pairs = pl.scan_parquet(paths).group_by(*IDS).len()
        repeated, extra, total = collect(
            pairs.select(
                (pl.col("len") > 1).sum().alias("repeated"),
                (pl.col("len").cast(pl.UInt64) - 1).sum().alias("excess"),
                pl.col("len").cast(pl.UInt64).sum().alias("scanned"),
            )
        ).row(0)
        duplicates += repeated
        excess += extra
        scanned += total
    if scanned != expected_rows:
        raise ValueError(f"去重中间文件行数为 {scanned}，预期 {expected_rows}")
    return duplicates, excess


def aggregate_histogram(histograms, *keys):
    return collect(histograms.group_by(*keys).agg(pl.col(*COUNTS).sum()).sort(*keys))


def number(value):
    return f"{value:.4f}" if value is not None else MISSING


def percent(numerator, denominator):
    return (
        f"{numerator / denominator:.4%}"
        if numerator is not None and denominator
        else MISSING
    )


def table(columns, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join(
        [line(columns), line(["---"] * len(columns)), *(line(row) for row in rows)]
    )


def weighted_median(frame, column):
    ordered = frame.sort(column)
    cumulative = np.cumsum(ordered["rows"].to_numpy(), dtype=np.uint64)
    if not len(cumulative):
        return None
    size = int(cumulative[-1])
    ranks = ((size + 1) // 2, (size + 2) // 2)
    values = ordered[column].to_numpy()[np.searchsorted(cumulative, ranks)]
    return float(values.mean())


def dimension_table(histograms, dimension, total):
    histogram = aggregate_histogram(histograms, dimension, *SECONDS)
    rows = []
    for group in histogram.partition_by(dimension, maintain_order=True):
        count = group["rows"].sum()
        ratios = group.filter(pl.col("duration") > 0).with_columns(
            (pl.col("timespent") / pl.col("duration")).alias("ratio")
        )
        rows.append(
            [
                group[dimension][0],
                count,
                percent(count, total),
                *(percent(group[name].sum(), count) for name in FEEDBACK),
                number(
                    (group["timespent"].cast(pl.UInt64) * group["rows"]).sum() / count
                ),
                number(weighted_median(group, "timespent")),
                number(weighted_median(ratios, "ratio")),
                ratios["rows"].sum(),
            ]
        )
    return table(
        [
            dimension,
            "曝光数",
            "占比",
            *(f"{name} 率" for name in FEEDBACK),
            "timespent 均值",
            "timespent 中位数",
            "timespent/duration 中位数",
            "有效比值数",
        ],
        rows,
    )


def duration_section(histograms, total, has_metadata):
    histogram = aggregate_histogram(histograms, *SECONDS)
    known = histogram.filter(pl.col("duration").is_not_null())
    known_rows = known["rows"].sum()
    times = dict(histogram.group_by("timespent").agg(pl.col("rows").sum()).iter_rows())
    durations = dict(known.group_by("duration").agg(pl.col("rows").sum()).iter_rows())
    cross = known.filter(pl.col("timespent") >= pl.col("duration"))["rows"].sum()
    thresholds = [
        ("duration=255", durations.get(255, 0), known_rows),
        ("timespent=255", times.get(255, 0), total),
        ("timespent≥duration", cross, known_rows),
    ]
    return [
        "## 5. 时长分布",
        f"有 duration 的曝光：{known_rows}/{total}（{percent(known_rows, total)}）。"
        if has_metadata
        else "duration 不可统计，缺少 item 元数据。",
        "duration 按曝光加权。`timespent≥duration` 的分母是能匹配到 duration 的曝光，包含零时长。",
        table(
            ["指标", "曝光数", "分母", "比例"],
            [
                (name, count, denominator, percent(count, denominator))
                if has_metadata or name == "timespent=255"
                else (name, MISSING, MISSING, MISSING)
                for name, count, denominator in thresholds
            ],
        ),
        table(
            [
                "秒数",
                "duration 曝光数",
                "duration 占比",
                "timespent 曝光数",
                "timespent 占比",
            ],
            [
                (
                    seconds,
                    durations.get(seconds, 0) if has_metadata else MISSING,
                    percent(durations.get(seconds, 0), known_rows),
                    times.get(seconds, 0),
                    percent(times.get(seconds, 0), total),
                )
                for seconds in sorted(times.keys() | durations.keys())
            ],
        ),
    ]


def item_coverage(items, ids):
    if ids is None:
        return MISSING, len(items), MISSING
    found = items.join(ids.to_frame(), on="item_id", how="semi").height
    return found, len(items), percent(found, len(items))


def run_audit(root, subset, output, *, pair_buckets=64):
    """Write the audit atomically. Return whether all authorized inputs were available."""
    if pair_buckets <= 0:
        raise ValueError("pair_buckets 必须大于零")
    if subset != "ur0.01":
        raise ValueError("此体检只支持 ur0.01 的发布目录结构")
    subset_root = root / "subsamples" / subset
    paths = {
        week: subset_root
        / ("validation" if week == PROTECTED_WEEK else "train")
        / f"week_{week:02}.parquet"
        for week in PUBLISHED_WEEKS
    }
    present = {week for week, path in paths.items() if path.is_file()}
    allowed = set(paths) - {PROTECTED_WEEK}
    if not (present & allowed):
        raise ValueError(f"{subset_root}: 没有可读取的周文件")

    metadata = root / "metadata"
    items_scan, item_rows, item_fields = describe_parquet(
        metadata / "items_metadata.parquet"
    )
    _, user_rows, user_fields = describe_parquet(metadata / "users_metadata.parquet")
    embedding_ids, embedding_rows, embedding_fields = describe_embeddings(
        metadata / "item_embeddings.npz"
    )
    durations = None
    if items_scan is not None:
        durations = collect(
            items_scan.select(
                pl.col("item_id").cast(pl.UInt32), pl.col("duration").cast(pl.UInt8)
            )
        )
        ids = durations["item_id"]
        if ids.null_count() or ids.n_unique() != len(ids):
            raise ValueError(
                "items_metadata.parquet: item_id 有空值或重复，无法安全关联 duration"
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".audit-", dir=output.parent) as directory:
        work = Path(directory)
        weeks, user_counts, histograms = [], [], []
        items = pl.DataFrame(schema={"item_id": pl.UInt32})
        for week, path in paths.items():
            label = path.stem
            if week not in allowed:
                status = (
                    "文件存在，隔离未读取" if week in present else "缺失，隔离未读取"
                )
                weeks.append((label, status, MISSING, MISSING, MISSING))
            elif week not in present:
                weeks.append((label, "缺失", MISSING, MISSING, MISSING))
            else:
                print(f"统计 {label}", file=sys.stderr, flush=True)
                users, seen_items, histogram = summarize_week(
                    path, durations, work, pair_buckets
                )
                weeks.append(
                    (label, "已统计", users["rows"].sum(), len(users), len(seen_items))
                )
                items = pl.concat([items, seen_items]).unique()
                user_counts.append(users)
                histograms.append(histogram)

        print("汇总跨周 user-item 重复、分布与元数据覆盖", file=sys.stderr, flush=True)
        users = (
            pl.concat(user_counts)
            .group_by("user_id")
            .agg(pl.col("rows", "dislike").sum())
        )
        total = users["rows"].sum()
        histogram = pl.scan_parquet(histograms)
        duplicate_pairs, excess_rows = count_duplicate_pairs(work, total)
        missing = (
            ", ".join(paths[week].stem for week in sorted(set(paths) - present)) or "无"
        )
        complete = (
            allowed <= present
            and durations is not None
            and user_rows != MISSING
            and embedding_ids is not None
        )
        sections = [
            f"# VK-LSVD `{subset}` 数据体检",
            (
                f"统计输入状态：{'齐全' if complete else '部分可用'}。实际读取 {len(histograms)} 周，"
                f"{total} 条曝光，{len(users)} 个用户，{len(items)} 个 item。以下统计仅基于实际读取的周。"
            ),
            "## 1. 周文件清单",
            (
                f"公开发布范围 week_00–week_25。本地存在 {len(present)}/{len(paths)} 个文件。"
                f"连续齐全：{'是' if len(present) == len(paths) else '否'}。缺失：{missing}。"
            ),
            table(("周文件", "状态", "行数", "用户数", "item 数"), weeks),
            "## 2. Place",
            (
                "占比分母为实际读取的全部曝光，反馈率为组内曝光比例。比值中位数使用匹配到正时长的曝光，"
                "时长以秒计，且保留达到 255 的原始值。"
            ),
            dimension_table(histogram, "place", total),
            "## 3. Platform 和 agent",
            "### platform",
            dimension_table(histogram, "platform", total),
            "### agent",
            dimension_table(histogram, "agent", total),
            "## 4. 用户交互与重复键",
            table(
                ("分位数", "每用户交互数"),
                [
                    (
                        f"P{q * 100:g}",
                        number(users["rows"].quantile(q, interpolation="linear")),
                    )
                    for q in QUANTILES
                ],
            ),
            f"重复 `(user_id, item_id)` 对数：{duplicate_pairs}。超出首次出现的行数：{excess_rows}。",
            *duration_section(histogram, total, durations is not None),
            "## 6. Dislike",
            f"dislike 总数：{users['dislike'].sum()}。每用户分布包含零 dislike 的用户。",
            table(
                ("每用户 dislike 数", "用户数"),
                users.group_by("dislike").len().sort("dislike").iter_rows(),
            ),
            "## 7. 元数据与 embedding",
            table(
                ("文件", "行数", "字段 / 状态"),
                [
                    ("items_metadata.parquet", item_rows, item_fields),
                    ("users_metadata.parquet", user_rows, user_fields),
                    ("item_embeddings.npz", embedding_rows, embedding_fields),
                ],
            ),
            "覆盖率按已读取曝光中的不同 item 计算。embedding 字段和行数来自 NPY header，覆盖率使用 item_id 数组。",
            table(
                ("来源", "找到的 item", "不同 item 总数", "覆盖率"),
                [
                    (
                        "item 元数据",
                        *item_coverage(
                            items, None if durations is None else durations["item_id"]
                        ),
                    ),
                    ("embedding", *item_coverage(items, embedding_ids)),
                ],
            ),
        ]
        temporary_report = work / "report.md"
        temporary_report.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
        temporary_report.replace(output)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/ur001.yaml"))
    parser.add_argument("--output", type=Path, default=Path("reports/data_audit.md"))
    parser.add_argument("--pair-buckets", type=int, default=64, help="磁盘去重分桶数")
    args = parser.parse_args()
    root = os.environ.get("VK_LSVD_DIR")
    if not root:
        parser.error("请设置 VK_LSVD_DIR 指向 VK-LSVD 数据目录")
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        complete = run_audit(
            Path(root),
            config["subset"],
            args.output,
            pair_buckets=args.pair_buckets,
        )
    except (
        ValueError,
        KeyError,
        OSError,
        BadZipFile,
        pl.exceptions.PolarsError,
    ) as error:
        print(f"数据体检失败：{error}", file=sys.stderr)
        return 2
    print(f"已写出 {args.output}（{'输入齐全' if complete else '仅部分输入可用'}）")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
