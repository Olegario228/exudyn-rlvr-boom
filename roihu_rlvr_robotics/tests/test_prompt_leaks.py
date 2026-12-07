"""W2: nothing in the prompt gives away the fault family."""
from __future__ import annotations

import math
import re
from collections import Counter

from roihu_rlvr_robotics import faults as F
from roihu_rlvr_robotics.tasks import render_prompt
from roihu_rlvr_robotics.tasks_v2 import ablate_evidence, instantiate_v2


def _text(raw: dict, tier: str) -> str:
    return "\n".join(m["content"] for m in render_prompt(instantiate_v2(raw, tier)))


def _strip_label_blocks(text: str) -> str:
    """Remove the places where label names legitimately appear (label list, glossary, easy-tier cookbook)."""
    text = re.sub(r"Fault labels \(choose one.*\n", "", text)
    text = re.sub(r"Label meanings:\n(  - .*\n)+", "", text)
    text = re.sub(r"Known fault labels and their repairs.*?\n\n", "", text, flags=re.S)
    return text


def test_no_family_name_outside_the_label_list(v2_sample):
    for name, raw in v2_sample.items():
        for tier in ("easy", "medium"):
            body = _strip_label_blocks(_text(raw, tier))
            for label in F.LABELS:
                assert label not in body, (name, tier, label)


def test_ticket_id_is_a_hash_and_hidden_fields_never_rendered(v2_sample):
    for name, raw in v2_sample.items():
        assert re.fullmatch(r"t_[0-9a-f]{16}", raw["ticket_id"])
        text = _text(raw, "medium")
        for sc in raw["hidden_scenarios"]:
            assert sc["scenario_id"] not in text
        # medium tier never shows a repair expression for a plant-side fault
        for expr in raw["reference_patch"].values():
            if "rest_reading" in expr or "k_act_est" in expr or "deg2rad" in expr or expr.startswith("-clamp"):
                assert expr not in text, (name, expr)
        body = _strip_label_blocks(text)
        for key in ("sensor_bias", "sensor_scale", "actuator_gain", "actuator_sign", "unclamped_drive", "fault_params"):
            assert key not in body


def test_one_template_for_every_ticket(v2_sample):
    listings, keys = set(), set()
    for raw in v2_sample.values():
        text = _text(raw, "medium")
        m = re.search(r"Design listing.*?\n(.*?)\n\nDiagnostic episode", text, flags=re.S)
        assert m
        listings.add(re.sub(r"\s+", " ", m.group(1)))
        keys.add(tuple(raw["patch_keys"]))
        assert raw["listing_lines"] == [list(x) for x in F.DESIGN_LISTING]
    assert len(listings) == 1
    assert keys == {tuple(F.PATCHABLE_KEYS)}


def test_evidence_permutation_keeps_original_grading_fields(v2_sample):
    tickets = [instantiate_v2(v2_sample[name], "medium") for name in ("ff_missing", "sensor_bias", "motor_polarity")]
    shuffled = ablate_evidence(tickets, "trace-shuffle", 8)
    by_trace = {t["diagnostic_trace"]: t for t in tickets}
    for original, changed in zip(tickets, shuffled, strict=True):
        donor = by_trace[changed["diagnostic_trace"]]
        assert donor["fault_labels"] != original["fault_labels"]
        for key in ("controller_consts", "controller_lines", "hidden_scenarios", "fault_labels", "reference_patch"):
            assert changed[key] == original[key]
        assert changed["prompt_calibration"]["k_act_est"] == donor["controller_consts"]["k_act_est"]
    raw_only = ablate_evidence(tickets, "raw-trace-shuffle", 8)
    assert all(a["diagnostic_features"] == b["diagnostic_features"] for a, b in zip(tickets, raw_only, strict=True))


def _template(symptom: str) -> str:
    return re.sub(r"[+-]?\d+(\.\d+)?", "#", symptom)


def test_symptom_text_is_not_one_to_one_with_family(v2_sample):
    """Normalized mutual information between the symptom template and the fault set stays below 1:
    several families share a symptom, and no template is unique to a single family."""
    singles = {k: v for k, v in v2_sample.items() if "+" not in k}
    by_template: dict[str, set] = {}
    for name, raw in singles.items():
        by_template.setdefault(_template(raw["symptom"]), set()).add(name)
    # At least one symptom is shared by different families (overlapping symptom groups)...
    assert any(len(v) >= 2 for v in by_template.values()), by_template
    # ...and the template alone cannot identify the family for most of them.
    ambiguous = sum(len(v) for v in by_template.values() if len(v) >= 2)
    assert ambiguous >= len(singles) // 2

    pairs = list(zip([_template(r["symptom"]) for r in v2_sample.values()], v2_sample.keys()))
    n = len(pairs)
    pj, ps, pf = Counter(pairs), Counter(s for s, _ in pairs), Counter(f for _, f in pairs)
    mi = sum(c / n * math.log((c / n) / ((ps[s] / n) * (pf[f] / n))) for (s, f), c in pj.items())
    h_f = -sum(c / n * math.log(c / n) for c in pf.values())
    assert mi / h_f < 0.85


def test_glossary_defines_every_label_identically_and_without_repairs(v2_sample):
    """Labels are the answer vocabulary, so every tier defines them; definitions never carry a repair expression."""
    blocks = set()
    for raw in v2_sample.values():
        text = _text(raw, "medium")
        m = re.search(r"Label meanings:\n((?:  - .*\n)+)", text)
        assert m
        blocks.add(m.group(1))
        assert [ln.split(":")[0].strip(" -") for ln in m.group(1).splitlines()] == list(F.LABELS)
        for token in ("k_act_est", "deg2rad", "rest_reading", "rest_true", "clamp(", "cos(", "err * dt", "=", "Repair"):
            assert token not in m.group(1), token
    assert len(blocks) == 1


def test_replay_reports_design_value_for_every_probe_and_hides_aborted_hold(v2_sample):
    saw_abort = False
    for raw in v2_sample.values():
        text = _text(raw, "medium")
        replay = re.search(r"firmware replay.*?\n((?:  .*\n)+)", text).group(1).splitlines()
        assert replay and all("(design" in ln for ln in replay), replay
        if raw["features"].get("violation"):
            saw_abort = True
            assert "steady_state_error=n/a" in text and "holding_torque_meas=n/a" in text
        assert "theta_ref_encoder" not in text and "sensor_minus_reference_encoder" not in text
    assert saw_abort


def test_reasoning_format_only_when_requested_and_contract_rules_are_stated(v2_sample):
    raw = v2_sample["kd_sign"]
    plain = _text(raw, "medium")
    with_reasoning = "\n".join(m["content"] for m in render_prompt(dict(instantiate_v2(raw, "medium"), reasoning=True)))
    assert '"reasoning"' not in plain and '"reasoning"' in with_reasoning
    for text in (plain, with_reasoning):
        assert "cannot use its own name" in text
        # the contract never tells the solver which expression repairs a firmware fault
        assert "from the design listing" not in text and "listing's line" not in text
    # the reasoning variant changes only the answer-format instructions, never the evidence
    evidence = lambda t: t[t.index("Ticket:"):t.index("Allowed scalar expressions")]
    assert evidence(plain) == evidence(with_reasoning)
