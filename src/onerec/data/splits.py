"""周级划分。

**受保护文件**（AGENTS.md 不变量 2）：修改本文件的 PR 标题必须加 `[EVAL-CHANGE]`，
经人工批准后才能合并。

划分依据 `docs/plan.md` §3.2：训练 week 00–23、验证 week 24、测试 week 25。
week 00–01 只作历史，不产生训练目标，因为 reward shaping 需要前几周的分布。
测试周只能通过 `scripts/final_eval.sh` 访问（不变量 3），所以本模块对它一律拒答。
"""

from __future__ import annotations

PUBLISHED_WEEKS = range(26)
TRAIN_WEEKS = range(24)
VAL_WEEK = 24
TEST_WEEK = 25
HISTORY_ONLY_WEEKS = (0, 1)
STAGES = ("train", "val")


def assert_week_allowed(week):
    """训练与调参路径上读取任何一周前都要先过这一关。"""
    if week == TEST_WEEK:
        raise ValueError(
            f"week_{TEST_WEEK} 是测试周，只能通过 scripts/final_eval.sh 访问"
            "（AGENTS.md 不变量 3）"
        )
    if week not in PUBLISHED_WEEKS:
        raise ValueError(f"week_{week} 不在公开发布范围 {PUBLISHED_WEEKS}")
    return week


def readable_weeks():
    """训练与调参阶段可以读取的周，按时间升序。"""
    return [week for week in PUBLISHED_WEEKS if week != TEST_WEEK]


def target_weeks(stage):
    """可以产生目标样本的周。week 00–01 只作历史。"""
    if stage == "train":
        return [week for week in TRAIN_WEEKS if week not in HISTORY_ONLY_WEEKS]
    if stage == "val":
        return [VAL_WEEK]
    raise ValueError(f"未知阶段 {stage!r}，可选 {STAGES}")


def week_directory(week):
    """周文件在数据集里的子目录。测试周在 validation/ 下。"""
    return "validation" if week == TEST_WEEK else "train"
