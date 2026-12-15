"""D2 数据管线的行为测试。

按 AGENTS.md「先写测试，再写实现」，本文件先于 build_events / labels / splits /
gpu_store 写成，钉住 docs/d2-data-pipeline.md §5 每一行失败模式。

固件（tests/fixtures/pipeline_events.json）是手算得出的，不是跑出来再抄回去的：
user 1 的全部 item duration=10（桶 3），feed 内 timespent 序列按周为
week_00 [2, 4, 6]、week_01 [8, 10]、week_02 [20]、week_03 [7, 255]，
因此 week_03 那条 timespent=7 的曝光，其因果分位只能是
#{2,4,6,8,10,20 ≤ 7} / 6 = 3/6 = 0.5。
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from onerec.data.build_events import build_events, load_events, parse_weeks
from onerec.data.build_events import main as cli_main
from onerec.data.config import DataConfig
from onerec.data.gpu_store import EventStore, estimate_bytes
from onerec.data.labels import compute_labels
from onerec.data.splits import (
    HISTORY_ONLY_WEEKS,
    TEST_WEEK,
    VAL_WEEK,
    assert_week_allowed,
    target_weeks,
)

FIXTURE = Path(__file__).parent / "fixtures" / "pipeline_events.json"
FEED = 0
# 固件只铺了这四周。缺周现在一律报错，所以跑子集要显式点名。
FIXTURE_WEEKS = (0, 1, 2, 3)
SCHEMA = {
    "user_id": pl.UInt32,
    "item_id": pl.UInt32,
    **dict.fromkeys(("place", "platform", "agent", "timespent"), pl.UInt8),
    **dict.fromkeys(
        ("like", "dislike", "share", "bookmark", "click_on_author", "open_comments"),
        pl.Boolean,
    ),
}
# user 1 的 item 全在桶 3（duration=10），user 2 的全在桶 5（duration=40）。
DURATIONS = {item: 10 for item in range(10, 20)} | {item: 40 for item in range(20, 40)}


@pytest.fixture
def config():
    """固件用的配置。阈值与 configs/data/ur001.yaml 的默认值一致。"""
    return DataConfig(feed_place=FEED, min_history=5, request_size=5)


@pytest.fixture
def dataset(tmp_path):
    """按真实目录结构铺开固件，并额外写一个不该被读取的 week_25。"""
    events = {
        week: rows
        for week, rows in json.loads(FIXTURE.read_text()).items()
        if week.startswith("week_")
    }
    subset = tmp_path / "subsamples" / "ur0.01"
    (subset / "train").mkdir(parents=True)
    (subset / "validation").mkdir(parents=True)
    for week, rows in events.items():
        pl.DataFrame(rows, schema=SCHEMA, orient="row").write_parquet(
            subset / "train" / f"{week}.parquet"
        )
    # 测试周：内容是一条会被一眼认出的脏数据，一旦被读进来，断言立刻可见。
    pl.DataFrame(
        [[999, 999, FEED, 0, 0, 200, True, False, False, False, False, False]],
        schema=SCHEMA,
        orient="row",
    ).write_parquet(subset / "validation" / f"week_{TEST_WEEK}.parquet")

    metadata = tmp_path / "metadata"
    metadata.mkdir()
    pl.DataFrame(
        {
            "item_id": pl.Series(list(DURATIONS), dtype=pl.UInt32),
            "author_id": pl.Series([1] * len(DURATIONS), dtype=pl.UInt32),
            "duration": pl.Series(list(DURATIONS.values()), dtype=pl.UInt8),
        }
    ).write_parquet(metadata / "items_metadata.parquet")
    pl.DataFrame(
        {
            "user_id": pl.Series([1, 2], dtype=pl.UInt32),
            "age": pl.Series([30, 40], dtype=pl.UInt8),
            "gender": pl.Series([0, 1], dtype=pl.UInt8),
            "geo": pl.Series([7, 7], dtype=pl.UInt8),
        }
    ).write_parquet(metadata / "users_metadata.parquet")
    return tmp_path


@pytest.fixture
def events(dataset, tmp_path, config):
    build_events(
        dataset, "ur0.01", tmp_path / "events", config=config, weeks=FIXTURE_WEEKS
    )
    return load_events(tmp_path / "events")


@pytest.fixture
def labels(events, dataset, config):
    return compute_labels(events, dataset, config=config)


def rows_of(events, user):
    """返回某用户的事件区间切片，顺序即时间序。"""
    start, stop = events.user_ptr[user], events.user_ptr[user + 1]
    return slice(int(start), int(stop))


# --- §5 行序即时序 -----------------------------------------------------------


def test_build_events_preserves_row_order(events):
    """行号必须在过滤之前取。

    固件里 user 2 的 feed 行被一条 place=1 的行从中间劈开，而 user 1 和 user 2
    的行在文件里是交替出现的。如果实现先按版面过滤再取行号，或者按 item_id
    之类排序，这里的 item 序列就会变样。
    """
    user_1 = events.item_idx[rows_of(events, 1)]
    assert [events.item_id[i] for i in user_1] == [10, 11, 12, 13, 28, 14, 15, 16, 17]
    user_2 = events.item_idx[rows_of(events, 2)]
    assert [events.item_id[i] for i in user_2] == [
        20,
        21,
        22,
        27,
        23,
        24,
        25,
        26,
        30,
        31,
        32,
        39,
    ]


def test_events_keep_every_place(events):
    """short 通路跨全部版面（plan §3.5），所以事件流不能只留 feed。"""
    places = events.place[rows_of(events, 2)]
    assert set(places.tolist()) == {0, 1}


def test_week_is_carried_per_event(events):
    """q 的因果检查要按周比较，所以每条事件都要带所在周。"""
    weeks = events.week[rows_of(events, 1)]
    assert weeks.tolist() == [0, 0, 0, 1, 1, 1, 2, 3, 3]


# --- §5 测试周隔离 -----------------------------------------------------------


def test_test_week_is_isolated(events):
    """week_25 的内容绝不能出现在事件流里。"""
    assert TEST_WEEK not in set(events.week.tolist())
    assert 999 not in set(events.item_id.tolist())


def test_reading_the_test_week_raises():
    """显式读取测试周必须抛异常，而不是悄悄返回空。"""
    with pytest.raises(ValueError, match=str(TEST_WEEK)):
        assert_week_allowed(TEST_WEEK)


# --- §5 伪 session -----------------------------------------------------------


def test_request_idx_does_not_cross_week(events):
    """请求按 (user, week) 内的 feed 序号整除 5，不跨周、不跨用户。

    user 2 在 week_00 有 7 条 feed 曝光（中间那条 place=1 不占序号），
    所以是 5+2 两个请求；week_01 的 3 条必须是新请求，不能接在上一周的尾巴上。
    """
    user_2 = rows_of(events, 2)
    requests = events.request_idx[user_2]
    places = events.place[user_2]
    weeks = events.week[user_2]

    assert (requests[places != FEED] == -1).all(), "非 feed 行必须是 -1"

    feed = places == FEED
    first_week = sorted(set(requests[feed & (weeks == 0)].tolist()))
    second_week = sorted(set(requests[feed & (weeks == 1)].tolist()))
    assert len(first_week) == 2, "7 条 feed 曝光应分成 5+2 两个请求"
    assert len(second_week) == 1
    assert not set(first_week) & set(second_week), "请求编号不能跨周复用"

    sizes = np.bincount(requests[feed] - requests[feed].min())
    assert sorted(sizes.tolist()) == [2, 3, 5]


# --- §5 因果分位 q -----------------------------------------------------------


def test_quantile_causal(events, labels):
    """手算对拍：同一个用户、同一个桶，三条目标三种结果。

    这是整个 D2 最关键的一个测试。三条目标分别覆盖「历史够用」「历史恰好达到
    下限」「历史不足」，而且只要实现把目标所在周自己的数据也算进分布，
    week_03 那条就会从 0.5 变成 4/7≈0.571，测试立刻红。
    """
    user_1 = rows_of(events, 1)
    q = labels.q[user_1]
    timespent = events.timespent[user_1]

    # week_03, timespent=7：历史 [2,4,6,8,10,20]，#{≤7}=3 → 3/6
    target = int(np.flatnonzero(timespent == 7)[0])
    assert q[target] == pytest.approx(0.5)

    # week_02, timespent=20：历史 [2,4,6,8,10] 恰好 5 条 → 5/5
    earlier = int(np.flatnonzero(timespent == 20)[0])
    assert q[earlier] == pytest.approx(1.0)

    # week_01, timespent=8：历史只有 [2,4,6] 三条，不足 min_history
    sparse = int(np.flatnonzero(timespent == 8)[0])
    assert np.isnan(q[sparse])

    # week_00 的三条没有任何更早的周
    assert np.isnan(q[:3]).all()


def test_quantile_ignores_other_places(events, labels, dataset, config):
    """q 的分布只用 feed 内历史（docs/decisions.md 2026-12-15）。

    user 2 的 place=1 那条 timespent=9 远高于它 feed 内的 5，一旦被算进分布，
    week_01 的分位就会变。
    """
    user_2 = rows_of(events, 2)
    feed_only = labels.q[user_2][events.place[user_2] == FEED]
    week_01 = feed_only[-3:]
    # feed 历史是 7 条 timespent=5。前两条 timespent=1 → #{≤1}/7 = 0；
    # 第三条 timespent=5 → 7/7 = 1.0。这一条是判别项：一旦把 place=1 那条
    # timespent=9 混进分布，分母变成 8，它就会掉到 7/8 = 0.875。
    assert week_01 == pytest.approx([0.0, 0.0, 1.0])


def test_censored_timespent_is_flagged_and_bounded(events, labels):
    """timespent=255 是 uint8 封顶，不是真实时长。"""
    user_1 = rows_of(events, 1)
    censored = int(np.flatnonzero(events.timespent[user_1] == 255)[0])
    assert labels.censored[user_1][censored]
    # q 取 P(T<255) 的下界：历史 6 条全部小于 255
    assert labels.q[user_1][censored] == pytest.approx(1.0)
    assert labels.censored[user_1].sum() == 1


def test_missing_quantiles_are_counted_not_dropped(labels):
    """q 缺失必须计数上报，不能当成 0 混进阈值判断。"""
    assert labels.stats["q_missing"] == int(np.isnan(labels.q).sum())
    assert labels.stats["q_missing"] > 0


# --- §5 标记 -----------------------------------------------------------------


def test_positive_and_sft_targets_follow_thresholds(events, labels):
    """is_pos 取 q≥0.75 或显式正反馈且未点踩；is_sft_target 取 q≥0.5 且未点踩。"""
    user_1 = rows_of(events, 1)
    timespent = events.timespent[user_1]
    middling = int(np.flatnonzero(timespent == 7)[0])  # q=0.5
    high = int(np.flatnonzero(timespent == 255)[0])  # q=1.0

    assert not labels.is_pos[user_1][middling]
    assert labels.is_sft_target[user_1][middling]
    assert labels.is_pos[user_1][high]
    assert labels.is_sft_target[user_1][high]


def test_explicit_feedback_counts_even_without_quantile(events, labels):
    """like 命中即为正反馈，不要求 q 可用；同时点踩则一票否决。"""
    user_2 = rows_of(events, 2)
    liked = int(np.flatnonzero(events.item_id[events.item_idx[user_2]] == 30)[0])
    both = int(np.flatnonzero(events.item_id[events.item_idx[user_2]] == 31)[0])
    assert labels.is_pos[user_2][liked]
    assert not labels.is_pos[user_2][both], "点踩必须否决显式正反馈"


def test_positive_pathway_is_feed_only(events, labels):
    """正反馈通路限 feed 内（docs/decisions.md 2026-12-14）。"""
    assert not labels.is_pos[events.place != FEED].any()


# --- §5 context 不穿越 -------------------------------------------------------


def test_no_leakage(events, labels, config):
    """context 的每一个下标都必须严格早于目标，正反馈通路同样。

    plan §8.4 要求抽 1 万个目标；固件只有十几条事件，所以这里把能抽的目标
    全抽一遍，再用固定种子重复采样，覆盖率比随机抽样更高。
    """
    store = EventStore(events, labels, config=config, stage="train", device="cpu")
    batch = store.sample(32, seed=0)

    target = batch["target"].numpy()
    for name in ("short_idx", "pos_idx"):
        idx = batch[name].numpy()
        mask = batch[name.replace("_idx", "_mask")].numpy()
        assert idx.shape[0] == target.shape[0]
        valid = mask.astype(bool)
        assert (idx[valid] < target[:, None].repeat(idx.shape[1], 1)[valid]).all(), (
            f"{name} 含有不早于目标的事件"
        )
        # 同一用户：context 不能跨到别人的事件区间里
        users = np.searchsorted(events.user_ptr, idx, side="right") - 1
        assert (
            users[valid]
            == batch["user"].numpy()[:, None].repeat(idx.shape[1], 1)[valid]
        ).all()

    # 正反馈通路取的必须真的是正反馈事件
    pos = batch["pos_idx"].numpy()[batch["pos_mask"].numpy().astype(bool)]
    assert labels.is_pos[pos].all()


def test_quantile_source_week_is_strictly_earlier(events, labels, config):
    """q 的来源周必须小于目标所在周——把它作为一条可断言的产出记录下来。"""
    assert (
        labels.q_source_week[~np.isnan(labels.q)] < events.week[~np.isnan(labels.q)]
    ).all()


def test_context_lengths_follow_config(events, labels, config):
    """context 形状由 config 决定，不许硬编码（AGENTS.md 不变量 4）。"""
    store = EventStore(events, labels, config=config, stage="train", device="cpu")
    batch = store.sample(4, seed=0)
    assert batch["short_idx"].shape[1] == config.ctx_short
    assert batch["pos_idx"].shape[1] == config.ctx_positive


def test_sampling_is_reproducible(events, labels, config):
    """同一个种子两次采样必须完全一致（AGENTS.md 技术约定）。"""
    store = EventStore(events, labels, config=config, stage="train", device="cpu")
    first = store.sample(8, seed=1234)
    second = store.sample(8, seed=1234)
    assert (first["target"] == second["target"]).all()
    assert (first["short_idx"] == second["short_idx"]).all()


# --- §5 产物与幂等 -----------------------------------------------------------


def test_rebuild_is_idempotent(dataset, tmp_path, config):
    """重复执行不产生第二份结果，也不在中途留下半成品。"""
    out = tmp_path / "events"
    first = build_events(dataset, "ur0.01", out, config=config, weeks=FIXTURE_WEEKS)
    second = build_events(dataset, "ur0.01", out, config=config, weeks=FIXTURE_WEEKS)
    assert first["fingerprint"] == second["fingerprint"]
    assert second["reused"] is True
    assert not list(out.parent.glob(".events-*")), "临时目录没有清理干净"


def test_config_change_refuses_stale_artifacts(dataset, tmp_path, config):
    """配置变了就不能拿旧产物充数。"""
    out = tmp_path / "events"
    build_events(dataset, "ur0.01", out, config=config, weeks=FIXTURE_WEEKS)
    changed = DataConfig(feed_place=FEED, min_history=5, request_size=3)
    with pytest.raises(ValueError, match="指纹"):
        build_events(dataset, "ur0.01", out, config=changed, weeks=FIXTURE_WEEKS)


def test_manifest_reports_what_was_filtered(dataset, tmp_path, config):
    """被过滤、无法分桶的行都要有数字，不允许静默消失。"""
    manifest = build_events(
        dataset, "ur0.01", tmp_path / "events", config=config, weeks=FIXTURE_WEEKS
    )
    assert manifest["rows_total"] == 27
    assert manifest["rows_feed"] == 25
    assert manifest["weeks_read"] == ["week_00", "week_01", "week_02", "week_03"]
    assert manifest["short_requests"] >= 1


def test_weeks_argument_limits_what_is_read(dataset, tmp_path, config):
    """小样本跑法：只读指定的周，且产物指纹与全量不同。"""
    small = build_events(
        dataset, "ur0.01", tmp_path / "small", config=config, weeks=[0, 1]
    )
    full = build_events(
        dataset, "ur0.01", tmp_path / "full", config=config, weeks=FIXTURE_WEEKS
    )
    assert small["weeks_read"] == ["week_00", "week_01"]
    assert small["rows_total"] < full["rows_total"]
    assert small["fingerprint"] != full["fingerprint"]


def test_quantile_groups_are_gathered_across_buckets(events, labels):
    """同一 (user, bucket) 的历史必须聚齐，不能按「相邻同值」切成碎片。

    固件里 user 1 的桶在时间序上是 3,3,3,3,5,3,3,3,3——桶 5 那条把桶 3 的历史
    劈成两段。按相邻变化分组的话，week_03 那条就只能看到后半段的历史，
    q 会从 3/6 变成别的数。这个 bug 在真实数据上表现为 feed 内 99.99% 的 q 缺失，
    而旧固件（每个用户只有一个桶）完全看不出来。
    """
    user_1 = rows_of(events, 1)
    buckets = labels.bucket[user_1]
    assert buckets.tolist() == [3, 3, 3, 3, 5, 3, 3, 3, 3], "固件要保证桶在时间序上交错"
    other = int(np.flatnonzero(buckets == 5)[0])
    assert np.isnan(labels.q[user_1][other]), "桶 5 没有更早的历史"
    target = int(np.flatnonzero(events.timespent[user_1] == 7)[0])
    assert labels.q[user_1][target] == pytest.approx(0.5)


# --- review 回归：目标池的周边界、采样流、越界、缺周 -------------------------


def test_target_pool_respects_stage(events, labels, config):
    """训练目标池不得含历史周和验证周，验证池只含验证周。

    回归测试。原先 EventStore 默认拿全部 is_sft_target 当目标池，
    splits.target_weeks 和 HISTORY_ONLY_WEEKS 写了却没人引用：真实三周产物里
    只作历史的 week_01 有 3,925,917 条进了训练池，验证周同理会混进来。
    这类错误不报错、不崩，只会让验证指标比真实水平好看。
    """
    unfiltered = events.week[np.flatnonzero(labels.is_sft_target)]
    assert set(unfiltered.tolist()) & set(HISTORY_ONLY_WEEKS), (
        "固件要保证未过滤的池里确实有历史周的样本，否则这条测试没有判别力"
    )

    train = EventStore(events, labels, config=config, stage="train", device="cpu")
    weeks = events.week[train.targets.numpy()]
    assert set(weeks.tolist()) <= set(target_weeks("train"))
    assert not set(weeks.tolist()) & set(HISTORY_ONLY_WEEKS)
    assert VAL_WEEK not in set(weeks.tolist())
    assert len(train.targets) > 0


def test_stage_must_be_given(events, labels, config):
    """漏传 stage 必须报错，而不是悄悄退回全集。"""
    with pytest.raises(TypeError):
        EventStore(events, labels, config=config, device="cpu")
    with pytest.raises(ValueError, match="未知阶段"):
        EventStore(events, labels, config=config, stage="all", device="cpu")


def test_empty_stage_pool_raises(events, labels, config):
    """固件没有验证周，验证池为空时要报错并说清是哪个阶段。"""
    with pytest.raises(ValueError, match="val"):
        EventStore(events, labels, config=config, stage="val", device="cpu")


def test_consecutive_samples_differ(events, labels, config):
    """连续采样必须推进生成器状态。

    回归测试：原先每次 sample() 都新建生成器并用同一个配置种子重置，
    连着抽两次拿到的是同一批样本。
    """
    store = EventStore(events, labels, config=config, stage="train", device="cpu")
    first = store.sample(32)
    second = store.sample(32)
    assert not (first["target"] == second["target"]).all()


def test_sample_sequence_is_reproducible_from_seed(events, labels, config):
    """同一种子的两次独立运行，整个 batch 序列都要一致。"""

    def run():
        store = EventStore(events, labels, config=config, stage="train", device="cpu")
        return [store.sample(16)["target"].tolist() for _ in range(3)]

    assert run() == run()


def test_sampler_state_round_trips(events, labels, config):
    """采样流要能随 checkpoint 存取，否则 --resume auto 之后就不可复现了。"""
    store = EventStore(events, labels, config=config, stage="train", device="cpu")
    store.sample(8)
    state = store.state_dict()
    expected = store.sample(8)["target"].tolist()

    resumed = EventStore(events, labels, config=config, stage="train", device="cpu")
    resumed.load_state_dict(state)
    assert resumed.sample(8)["target"].tolist() == expected


def test_empty_positive_history_is_safe(events, labels, config):
    """末尾用户没有正反馈时，正反馈通路要给出全零掩码而不是越界。

    回归测试：原先先 gather 再应用掩码，而排在最后一个正反馈之后的用户，
    其空区间起点正好等于 len(pos_idx)，合法目标会触发 IndexError。
    固件里的 user 3 就是这种用户。
    """
    user_3 = rows_of(events, 3)
    assert not labels.is_pos[user_3].any(), "user 3 要保持零正反馈"
    # user 3 在 week_02 有一条 q=0.6 的合法训练目标：≥ sft 阈值 0.5 成为目标，
    # 又 < pos 阈值 0.75 所以它自己也不是正反馈。
    targets = np.flatnonzero(labels.is_sft_target)
    targets = targets[(targets >= user_3.start) & (targets < user_3.stop)]
    assert len(targets) == 1

    store = EventStore(
        events, labels, config=config, stage="train", device="cpu", targets=targets
    )
    batch = store.sample(4, seed=0)
    assert batch["pos_mask"].sum() == 0


def test_explicit_weeks_must_all_exist(dataset, tmp_path, config):
    """显式指定周时缺一个就报错，不能静默少读。

    回归测试：原先显式请求 [0, 1] 而只有 week_00 时会直接返回一周，
    迁到云机碰上缺周，预处理照常完成，因果分位却用了不完整的历史。
    """
    missing = tmp_path / "partial"
    (missing / "subsamples" / "ur0.01" / "train").mkdir(parents=True)
    source = dataset / "subsamples" / "ur0.01" / "train" / "week_00.parquet"
    (missing / "subsamples" / "ur0.01" / "train" / "week_00.parquet").write_bytes(
        source.read_bytes()
    )
    with pytest.raises(ValueError, match="week_01"):
        build_events(missing, "ur0.01", tmp_path / "out", config=config, weeks=[0, 1])


def test_capacity_estimate_covers_every_array(events, labels, config):
    """显存估算要把 user_ptr、pos_idx、targets 都算进去，不能只按事件数估。"""
    store = EventStore(events, labels, config=config, stage="train", device="cpu")
    required = store.required_bytes()
    assert required > len(events) * 8
    assert required >= sum(
        tensor.element_size() * tensor.nelement()
        for tensor in (store.user_ptr, store.pos_idx, store.targets)
    )


def test_custom_targets_must_match_stage(events, labels, config):
    """自定义 targets 也要过周隔离。

    回归测试：stage 原先只过滤自动生成的池，调用方自己传 targets 就能绕过去——
    train 阶段抽到历史周和验证周，val 阶段抽到训练周。这个口子比默认池那个更隐蔽，
    因为它看起来像「我知道自己在做什么」的逃生舱；而本文件先前那条空正反馈测试
    用的正是这个后门。
    """
    history = np.flatnonzero(np.isin(events.week, HISTORY_ONLY_WEEKS))
    with pytest.raises(ValueError, match="week"):
        EventStore(
            events,
            labels,
            config=config,
            stage="train",
            device="cpu",
            targets=history,
        )

    train_week = np.flatnonzero(events.week == 2)
    with pytest.raises(ValueError, match="week"):
        EventStore(
            events,
            labels,
            config=config,
            stage="val",
            device="cpu",
            targets=train_week,
        )


def test_custom_targets_are_range_checked(events, labels, config):
    """越界下标要当场报错，而不是等 gather 的时候才炸。"""
    with pytest.raises(ValueError, match="越界"):
        EventStore(
            events,
            labels,
            config=config,
            stage="train",
            device="cpu",
            targets=np.array([len(events)]),
        )


def test_custom_targets_must_be_in_feed(events, labels, config):
    """目标必须在 feed 内——非 feed 的曝光不是推荐系统要预测的东西。"""
    # 要挑落在合法训练周里的那条，否则先撞上周检查、测不到 place 这一关
    off_feed = np.flatnonzero((events.place != FEED) & (events.week == 2))
    assert len(off_feed)
    with pytest.raises(ValueError, match="place"):
        EventStore(
            events,
            labels,
            config=config,
            stage="train",
            device="cpu",
            targets=off_feed,
        )


def test_capacity_is_checked_before_allocation(events, labels, config, monkeypatch):
    """显存检查必须发生在任何张量落到 device 之前，且估算值要和实际占用一致。

    回归测试：原先检查发生在 11 个张量都 to(device) 之后——不足时先触发的是 OOM，
    刚好装得下时又会拿「总需求」和「分配后的剩余」比较而误报。这里用探针记录
    检查发生时有没有张量已经分配出来。
    """
    seen = {}
    original = EventStore._check_capacity

    def spy(self, required):
        seen["required"] = required
        seen["already_allocated"] = hasattr(self, "user_ptr")
        return original(self, required)

    monkeypatch.setattr(EventStore, "_check_capacity", spy)
    store = EventStore(events, labels, config=config, stage="train", device="cpu")

    assert seen["already_allocated"] is False, "检查时已经有张量分配出来了"
    assert seen["required"] == store.required_bytes()
    assert seen["required"] == estimate_bytes(events, labels, store.targets.numpy())


def test_default_requires_every_expected_week(dataset, tmp_path, config):
    """默认全扫时缺周也要报错，不能产出一份历史不完整却能加载的产物。

    回归测试：原先默认调用只把缺的周记进 manifest 的 weeks_missing 就继续了，
    云机下载不全时会悄悄生成这种产物。固件只有四周，所以默认调用必然命中。
    """
    with pytest.raises(ValueError, match="week_04"):
        build_events(dataset, "ur0.01", tmp_path / "out", config=config)


def test_week_spec_is_parsed_and_normalised():
    """--weeks 接受单周、区间和逗号组合，去重并升序。"""
    assert parse_weeks("3") == [3]
    assert parse_weeks("0-3") == [0, 1, 2, 3]
    assert parse_weeks("0-1,5") == [0, 1, 5]
    assert parse_weeks("5, 0-1 ,5") == [0, 1, 5]
    for bad in ("", "a", "0-", "3-1", "1--2", "-1"):
        with pytest.raises(ValueError):
            parse_weeks(bad)


def write_config(tmp_path, config):
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config.as_dict()), encoding="utf-8")
    return path


def test_cli_builds_the_artifact(dataset, tmp_path, config, monkeypatch, capsys):
    """一条命令产出事件流，并把 manifest 的要点打到 stdout。"""
    monkeypatch.setenv("VK_LSVD_DIR", str(dataset))
    out = tmp_path / "events"
    code = cli_main(
        [
            "--config",
            str(write_config(tmp_path, config)),
            "--output",
            str(out),
            "--weeks",
            "0-3",
        ]
    )
    assert code == 0
    assert (out / "manifest.json").exists()
    assert "27" in capsys.readouterr().out  # rows_total
    assert load_events(out).week.max() == 3


def test_cli_refuses_the_test_week(dataset, tmp_path, config, monkeypatch, capsys):
    """不变量 3：测试周只能走 scripts/final_eval.sh，预处理入口必须挡住它。

    回归测试：入口脚本是最容易把 `--weeks 0-25` 顺手敲进去的地方。
    """
    monkeypatch.setenv("VK_LSVD_DIR", str(dataset))
    code = cli_main(
        [
            "--config",
            str(write_config(tmp_path, config)),
            "--output",
            str(tmp_path / "events"),
            "--weeks",
            f"0-{TEST_WEEK}",
        ]
    )
    assert code == 2
    assert str(TEST_WEEK) in capsys.readouterr().err
    assert not (tmp_path / "events").exists()


def test_cli_requires_the_data_dir(tmp_path, config, monkeypatch, capsys):
    """VK_LSVD_DIR 没设就报错，不去猜一个默认路径（AGENTS.md 数据位置）。"""
    monkeypatch.delenv("VK_LSVD_DIR", raising=False)
    with pytest.raises(SystemExit):
        cli_main(["--config", str(write_config(tmp_path, config))])
    assert "VK_LSVD_DIR" in capsys.readouterr().err


def test_cli_reuses_a_matching_artifact(dataset, tmp_path, config, monkeypatch, capsys):
    """重复执行不重算：指纹一致时直接复用，并说清楚是复用。"""
    monkeypatch.setenv("VK_LSVD_DIR", str(dataset))
    argv = [
        "--config",
        str(write_config(tmp_path, config)),
        "--output",
        str(tmp_path / "events"),
        "--weeks",
        "0-3",
    ]
    assert cli_main(argv) == 0
    capsys.readouterr()
    assert cli_main(argv) == 0
    assert "复用" in capsys.readouterr().out


def test_output_is_checked_before_scanning(dataset, tmp_path, config, monkeypatch):
    """产物路径写不出去时，要在扫描之前就报错。

    回归测试：实跑时 `--output /dev/null/nope` 先把真实数据全量排了一遍，
    最后才在 rename 那一步失败。全量是 3.76 亿行的全局排序，一个打错的路径
    不该在一小时之后才报出来。
    """
    import onerec.data.build_events as module

    def forbidden(*args, **kwargs):
        raise AssertionError("在确认产物路径之前就开始扫描了")

    monkeypatch.setattr(module, "scan_week", forbidden)
    blocker = tmp_path / "blocker"
    blocker.write_text("不是目录")
    with pytest.raises((ValueError, OSError)):
        build_events(
            dataset,
            "ur0.01",
            blocker / "events",
            config=config,
            weeks=FIXTURE_WEEKS,
        )
