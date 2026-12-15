"""数据管线的配置。

AGENTS.md 不变量 4：超参数一律放在 `configs/` 下的 yaml 里，代码只读不写死。
本模块把 yaml 读成一个冻结的 dataclass，并给出影响产物的字段指纹，
用来判断已有产物能不能复用（见 `build_events`）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

# 只有这些字段会改变事件流产物的内容；阈值类字段只影响标签，不影响事件流。
ARTIFACT_FIELDS = ("subset", "feed_place", "request_size")


@dataclass(frozen=True)
class DataConfig:
    subset: str = "ur0.01"
    feed_place: int = 0
    bucket_log_base: int = 2
    min_history: int = 5
    pos_threshold: float = 0.75
    sft_threshold: float = 0.5
    ctx_short: int = 20
    ctx_positive: int = 256
    censor_value: int = 255
    request_size: int = 5
    device: str = "cpu"
    seed: int = 0

    def __post_init__(self):
        if self.request_size < 1:
            raise ValueError("request_size 必须大于零")
        if self.min_history < 1:
            raise ValueError("min_history 必须大于零")
        if self.bucket_log_base <= 1:
            raise ValueError("bucket_log_base 必须大于 1")
        if not 0 < self.censor_value <= 255:
            raise ValueError("censor_value 必须落在 1–255")
        for name in ("pos_threshold", "sft_threshold"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} 必须落在 0–1")

    @classmethod
    def load(cls, path):
        """从 yaml 读取；yaml 里出现未知字段时报错，避免配置项写错了还静默生效。"""
        values = yaml.safe_load(Path(path).read_text()) or {}
        known = {field.name for field in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"{path}: 未知配置项 {sorted(unknown)}")
        return cls(**values)

    def fingerprint(self):
        payload = {name: getattr(self, name) for name in ARTIFACT_FIELDS}
        digest = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(digest).hexdigest()[:16]

    def as_dict(self):
        return asdict(self)
