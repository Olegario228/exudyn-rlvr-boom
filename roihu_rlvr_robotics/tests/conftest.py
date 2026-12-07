"""Shared fixtures: a small v2 ticket sample (one ticket per fault family plus a few pairs)."""
from __future__ import annotations

import pytest

from roihu_rlvr_robotics import faults as F
from roihu_rlvr_robotics import tasks_v2 as T

SAMPLE_PAIRS = [
    ("ff_missing", "sensor_bias"),
    ("kd_sign", "motor_polarity"),
    ("integrator_dt", "sensor_bias"),
    ("cmd_unclamped", "kd_sign"),
    ("ff_sign", "windup_gain"),
]


@pytest.fixture(scope="session")
def v2_sample() -> dict[str, dict]:
    """name -> raw v2 ticket, built with a forced fault set (generation is otherwise unchanged)."""
    orig = T.sample_fault_set
    out: dict[str, dict] = {}
    try:
        for i, fams in enumerate([[n] for n in F.LABELS] + [list(p) for p in SAMPLE_PAIRS]):
            T.sample_fault_set = lambda split, idx, retry=0, fams=fams: list(fams)
            out["+".join(fams)] = T.build_ticket_v2("dev", 100 + i)
    finally:
        T.sample_fault_set = orig
    return out
