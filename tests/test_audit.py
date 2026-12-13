import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from onerec.data.audit import run_audit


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
        **dict.fromkeys(("like", "dislike", "share", "open_comments"), pl.Boolean),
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


def test_audit_reports_counts_rates_and_coverage(dataset, tmp_path):
    report = tmp_path / "audit.md"
    assert not run_audit(dataset, "ur0.01", report, pair_buckets=2)
    text = report.read_text()
    assert "| week_00 | 已统计 | 3 | 2 | 3 |" in text
    assert "| week_01 | 缺失 | — | — | — |" in text
    assert "| week_02 | 已统计 | 3 | 2 | 3 |" in text
    assert "| week_25 | 文件存在，隔离未读取 | — | — | — |" in text
    assert (
        "| 1 | 3 | 50.0000% | 66.6667% | 33.3333% | 33.3333% | 0.0000% | 10.0000 | 10.0000 | 1.0000 | 3 |"
        in text
    )
    assert "### platform" in text and "### agent" in text
    assert "| 1 | 1 |" in text  # 1 user with 1 dislike
    assert "| 0 | 2 |" in text  # 2 users with no dislikes
    assert "重复 `(user_id, item_id)` 对数：1" in text
    assert "超出首次出现的行数：1" in text
    assert "| duration=255 | 1 | 5 | 20.0000% |" in text
    assert "| timespent=255 | 1 | 6 | 16.6667% |" in text
    assert "| timespent≥duration | 4 | 5 | 80.0000% |" in text
    assert "| item 元数据 | 4 | 5 | 80.0000% |" in text
    assert "| embedding | 3 | 5 | 60.0000% |" in text
    assert "embedding: float16[64]" in text


def test_audit_without_metadata_marks_unavailable(dataset, tmp_path):
    for file in (dataset / "metadata").iterdir():
        file.unlink()
    report = tmp_path / "audit.md"
    assert not run_audit(dataset, "ur0.01", report, pair_buckets=2)
    assert "| duration=255 | — | — | — |" in report.read_text()
    assert "| item 元数据 | — | 5 | — |" in report.read_text()
    assert "重复 `(user_id, item_id)` 对数：1" in report.read_text()


def test_bad_metadata_preserves_previous_report(dataset, tmp_path):
    pl.DataFrame(
        {"item_id": [10, 10], "duration": [10, 20]},
        schema={"item_id": pl.UInt32, "duration": pl.UInt8},
    ).write_parquet(dataset / "metadata" / "items_metadata.parquet")
    report = tmp_path / "audit.md"
    report.write_text("previous report")
    with pytest.raises(ValueError, match="item_id"):
        run_audit(dataset, "ur0.01", report, pair_buckets=2)
    assert report.read_text() == "previous report"
