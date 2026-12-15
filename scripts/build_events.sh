#!/usr/bin/env bash
# 全量预处理：把按周切分的 parquet 变成 GPU 常驻事件流。
# 用法：scripts/build_events.sh [--weeks 0-3] [--output artifacts/events]
set -euo pipefail

: "${VK_LSVD_DIR:?请设置 VK_LSVD_DIR 指向 VK-LSVD 数据目录}"
if [[ "$VK_LSVD_DIR" != /* ]]; then
    export VK_LSVD_DIR="$PWD/$VK_LSVD_DIR"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

exec uv run --locked python -m onerec.data.build_events "$@"
