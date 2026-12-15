import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from onerec.data.audit import run_audit

# 固件里 place=2 当 feed：user 2 在 place=1 和 place=2 各有一条曝光，
# user 1 完全不在 feed 内，用来钉住「全量口径」与「feed 口径」的差别。
FEED = 2


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "data"
    subset = root / "subsamples" / "ur0.01"
    (subset / "train").mkdir(parents=True)
    (subset / "validation").mkdir()
    (subset / "validation" / "week_25.parquet").write_text("protected")
    fixtures = Path(__file__).parent / "fixtures"
    events = json.loads((fixtures / "audit_events.json").read_text())
    schema = {
        "user_id": pl.UInt32,
        "item_id": pl.UInt32,
        **dict.fromkeys(("place", "platform", "agent", "timespent"), pl.UInt8),
        **dict.fromkeys(
            (
                "like",
                "dislike",
                "share",
                "bookmark",
                "click_on_author",
                "open_comments",
            ),
            pl.Boolean,
        ),
    }
    for week, rows in events.items():
        pl.DataFrame(rows, schema=schema, orient="row").write_parquet(
            subset / "train" / f"{week}.parquet"
        )
    metadata = root / "metadata"
    metadata.mkdir()
    pl.DataFrame(
        {"item_id": [10, 20, 30, 50], "duration": [10, 10, 255, 0]},
        schema={"item_id": pl.UInt32, "duration": pl.UInt8},
    ).write_parquet(metadata / "items_metadata.parquet")
    pl.DataFrame({"user_id": [1, 2, 3], "age": [18, 20, 25]}).write_parquet(
        metadata / "users_metadata.parquet"
    )
    np.savez_compressed(
        metadata / "item_embeddings.npz",
        item_id=np.array([10, 20, 50, 60], dtype=np.uint32),
        embedding=np.zeros((4, 64), dtype=np.float16),
    )
    return root


def audit(dataset, tmp_path, **kwargs):
    report = tmp_path / "audit.md"
    complete = run_audit(dataset, "ur0.01", report, feed_place=FEED, **kwargs)
    return complete, report.read_text()


def test_audit_reports_counts_rates_and_coverage(dataset, tmp_path):
    complete, text = audit(dataset, tmp_path, pair_buckets=2)
    assert not complete
    assert "| week_00 | 已统计 | 3 | 2 | 3 |" in text
    assert "| week_01 | 缺失 | — | — | — |" in text
    assert "| week_02 | 已统计 | 4 | 3 | 4 |" in text
    assert "| week_25 | 文件存在，隔离未读取 | — | — | — |" in text
    assert "### platform" in text and "### agent" in text
    assert "重复 `(user_id, item_id)` 对数：1" in text
    assert "超出首次出现的行数：1" in text
    assert "| item 元数据 | 4 | 6 | 66.6667% |" in text
    assert "| embedding | 4 | 6 | 66.6667% |" in text
    assert "embedding: float16[64]" in text


def test_header_states_global_and_feed_scope(dataset, tmp_path):
    """头部要同时给出全量和 feed 内的三项总数，并说明哪些小节换了口径。"""
    _, text = audit(dataset, tmp_path, pair_buckets=2)
    assert "7 条曝光，3 个用户，6 个 item" in text
    assert "feed（place=2）内 3 条曝光，2 个用户，3 个 item" in text
    assert "§2 和 §3 为全部版面的横向对比，§4 起限定在 feed 内" in text


def test_place_table_stays_global(dataset, tmp_path):
    """§2 必须保持全量口径，否则就没法用它来选 feed。"""
    _, text = audit(dataset, tmp_path, pair_buckets=2)
    assert "| 覆盖用户 | 用户覆盖率 | 按周用户覆盖率 | 人均曝光 |" in text
    # place=1：4 条曝光来自 2 个用户，按周 median(1/2, 2/3)
    assert (
        "| 1 | 4 | 57.1429% | 2 | 66.6667% | 58.3333% | 2.0000 "
        "| 50.0000% | 25.0000% | 25.0000% | 50.0000% | 0.0000% | 0.0000% "
        "| 15.0000 | 15.0000 | 1.0000 | 3 |" in text
    )
    # place=2：3 条曝光来自 2 个用户，按周 median(1/2, 1/3)
    assert (
        "| 2 | 3 | 42.8571% | 2 | 66.6667% | 41.6667% | 1.5000 "
        "| 0.0000% | 0.0000% | 0.0000% | 0.0000% | 33.3333% | 33.3333% "
        "| 89.0000 | 8.0000 | 1.0000 | 1 |" in text
    )
    # agent=2 只出现在 week_02，缺席的 week_00 按 0 计：median(0, 1/3)
    assert "| 2 | 2 | 28.5714% | 1 | 33.3333% | 16.6667% | 2.0000 |" in text


def test_user_section_is_feed_scoped(dataset, tmp_path):
    """§4 只统计 feed 内有曝光的用户，并分列全量交互数与 feed 曝光数。

    user 2 全量 2 条、feed 内 1 条，两列因此不同；user 1 不在 feed 内，被排除。
    """
    _, text = audit(dataset, tmp_path, pair_buckets=2)
    assert "feed 内有曝光的用户：2/3" in text
    assert "另 1 个用户在 feed 内没有曝光，已排除" in text
    assert (
        "| 分位数 | 每用户交互数 | 每用户 feed 曝光数 | 每用户 feed 显式正反馈数 |"
        in text
    )
    assert "| P0 | 2.0000 | 1.0000 | 0.0000 |" in text
    assert "| P25 | 2.0000 | 1.2500 | 0.2500 |" in text
    assert "| P50 | 2.0000 | 1.5000 | 0.5000 |" in text
    assert "| P100 | 2.0000 | 2.0000 | 1.0000 |" in text


def test_duplicate_check_stays_global(dataset, tmp_path):
    """重复键是数据完整性检查，必须覆盖全部版面，不能被 feed 过滤削弱。"""
    _, text = audit(dataset, tmp_path, pair_buckets=2)
    assert "重复 `(user_id, item_id)` 对数：1" in text
    assert "全部版面" in text


def test_item_frequency_is_feed_scoped(dataset, tmp_path):
    """§5 只数 feed 内的曝光，并给出进入 feed 的 item 数（tokenizer 词表规模）。"""
    _, text = audit(dataset, tmp_path, pair_buckets=2)
    assert "## 5. item 曝光频次" in text
    assert "在 feed 内有曝光的 item：3/6（50.0000%）" in text
    assert "曝光少于 10 次的 item：3/3（100.0000%），占曝光 100.0000%。" in text
    assert "| 1 | 3 | 100.0000% | 3 | 100.0000% |" in text
    assert "| 2–4 | 0 | 0.0000% | 0 | 0.0000% |" in text
    assert "| ≥1000 | 0 | 0.0000% | 0 | 0.0000% |" in text


def test_duration_section_is_feed_scoped(dataset, tmp_path):
    """§6 的分母换成 feed 内曝光：item 40 没有 duration，item 30/50 有。"""
    _, text = audit(dataset, tmp_path, pair_buckets=2)
    assert "有 duration 的曝光：2/3（66.6667%）" in text
    assert "duration 取值范围：0–255" in text
    assert "| duration=255 | 1 | 2 | 50.0000% |" in text
    assert "| timespent=255 | 1 | 3 | 33.3333% |" in text
    assert "| timespent≥duration | 2 | 2 | 100.0000% |" in text


def test_dislike_section_is_feed_scoped(dataset, tmp_path):
    """feed 内两个用户都没点踩；place=1 里那条点踩不计入。"""
    _, text = audit(dataset, tmp_path, pair_buckets=2)
    assert "dislike 总数：0" in text
    assert "| 每用户 dislike 数 | 用户数 |\n| --- | --- |\n| 0 | 2 |" in text


def test_unknown_feed_place_is_rejected(dataset, tmp_path):
    """feed 在已读取的周里没有曝光时必须报错，而不是写出一份全是零的报告。"""
    report = tmp_path / "audit.md"
    report.write_text("previous report")
    with pytest.raises(ValueError, match="place=9"):
        run_audit(dataset, "ur0.01", report, feed_place=9, pair_buckets=2)
    assert report.read_text() == "previous report"


def test_audit_without_metadata_marks_unavailable(dataset, tmp_path):
    for file in (dataset / "metadata").iterdir():
        file.unlink()
    complete, text = audit(dataset, tmp_path, pair_buckets=2)
    assert not complete
    assert "| duration=255 | — | — | — |" in text
    assert "| item 元数据 | — | 6 | — |" in text
    assert "重复 `(user_id, item_id)` 对数：1" in text
    # item 侧统计只依赖曝光，缺元数据时照常产出
    assert "| 1 | 3 | 100.0000% | 3 | 100.0000% |" in text


def test_bad_metadata_preserves_previous_report(dataset, tmp_path):
    pl.DataFrame(
        {"item_id": [10, 10], "duration": [10, 20]},
        schema={"item_id": pl.UInt32, "duration": pl.UInt8},
    ).write_parquet(dataset / "metadata" / "items_metadata.parquet")
    report = tmp_path / "audit.md"
    report.write_text("previous report")
    with pytest.raises(ValueError, match="item_id"):
        run_audit(dataset, "ur0.01", report, feed_place=FEED, pair_buckets=2)
    assert report.read_text() == "previous report"
