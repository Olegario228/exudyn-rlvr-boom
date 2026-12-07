"""Shortcut library and gate on a small sampled split (W1)."""
from __future__ import annotations

from roihu_rlvr_robotics import shortcuts as S


def test_no_shortcut_survives_any_sample_ticket(v2_sample):
    for name, raw in v2_sample.items():
        assert S.surviving_shortcuts(raw) == {}, name


def test_gate_reports_graded_and_physical_shares(v2_sample):
    tickets = list(v2_sample.values())
    st = S.gate_stats(tickets)
    assert st["n_tickets"] == len(tickets)
    rows = st["shortcuts"]
    # The collateral-edit rule is what stops a "calibrated, fix everything" patch from passing.
    assert rows["calibrated_universal"]["graded_pass_share"] == 0.0
    assert rows["calibrated_universal"]["physical_pass_share"] > 0.0
    assert rows["empty"]["graded_pass_share"] == 0.0
    assert rows["zero_all_lines"]["graded_pass_share"] == 0.0
    assert rows["design_reflash_all"]["graded_pass_share"] == 0.0
    # Each repair passes at most the tickets whose reference it is (singles of its class plus equivalents).
    for fam in ("sensor_bias", "kd_sign", "motor_polarity"):
        owners = [n for n, r in v2_sample.items() if r["fault_labels"] == [fam]]
        assert rows[f"repair:{fam}"]["graded_pass_share"] == len(owners) / len(tickets)


def test_behavioural_equivalence(v2_sample):
    # the calibrated repair divides by k_act_est ~ 1 on a cmd_unclamped ticket: a valid alternative repair
    uni_cmd = {"u_cmd": "clamp(u_unsat / k_act_est, -tau_max, tau_max)"}
    assert S.behaviorally_equivalent(v2_sample["cmd_unclamped"], uni_cmd)
    # ...but not on an actuator_gain ticket's polarity cousin
    assert not S.behaviorally_equivalent(v2_sample["motor_polarity"], {"u_cmd": "clamp(u_unsat, -tau_max, tau_max)"})
    assert S.behaviorally_equivalent(v2_sample["ff_missing"], dict(v2_sample["ff_missing"]["reference_patch"]))


def test_library_covers_every_family_and_the_named_shortcuts():
    lib = S.shortcut_library()
    from roihu_rlvr_robotics.faults import LABELS

    assert all(f"repair:{f}" in lib for f in LABELS)
    assert {"empty", "zero_all_lines", "design_reflash_all", "calibrated_universal", "feedforward_only",
            "integrator_only_no_ff", "clamp_only"} <= set(lib)
