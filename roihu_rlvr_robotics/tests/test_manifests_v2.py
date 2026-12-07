"""v2 split design: seed disjointness, hash reproducibility, held-out combinations, sampling shares (D1)."""
from __future__ import annotations

import json
from collections import Counter

import pytest

from roihu_rlvr_robotics import faults as F
from roihu_rlvr_robotics import tasks_v2 as T

N_DRAWS = 3000


def _draws(split: str, n: int = N_DRAWS) -> list[list[str]]:
    return [T.sample_fault_set(split, i) for i in range(n)]


def test_held_out_families_and_pairs_never_appear_in_training_distribution_splits():
    held_f, held_p = set(F.HELD_OUT_FAMILIES), {tuple(sorted(p)) for p in F.held_out_pairs()}
    for split in T.SEEN_DISTRIBUTION_SPLITS:
        for fs in _draws(split):
            assert not held_f & set(fs), (split, fs)
            if len(fs) == 2:
                assert tuple(sorted(fs)) not in held_p, (split, fs)


def test_unseen_splits_contain_only_unseen_material():
    held_p = {tuple(sorted(p)) for p in F.held_out_pairs()}
    seen_p = {tuple(sorted(p)) for p in F.seen_pairs()}
    assert held_p and seen_p and not held_p & seen_p
    repair_bin = lambda fs: tuple(sorted(map(F.bin_of, fs)))
    assert {repair_bin(p) for p in held_p}.isdisjoint({repair_bin(p) for p in seen_p})
    for split in T.UNSEEN_COMBO_SPLITS:
        assert all(len(fs) == 2 and tuple(sorted(fs)) in held_p for fs in _draws(split, 500))
    fam = _draws("test_unseen_family", 500)
    assert all(set(fs) & set(F.HELD_OUT_FAMILIES) for fs in fam)
    assert any(len(fs) == 1 for fs in fam) and any(len(fs) == 2 for fs in fam)


def test_every_training_family_is_seen_alone_and_in_a_seen_pair():
    fams = set(F.train_families())
    singles = {fs[0] for fs in _draws("train", 1500) if len(fs) == 1}
    in_pairs = {f for p in F.seen_pairs() for f in p}
    assert fams <= singles and fams <= in_pairs
    for a, b in F.all_pairs(list(F.LABELS)):
        assert F.valid_pair(a, b) and F.FAULTS[a].group != F.FAULTS[b].group


@pytest.mark.parametrize("split", T.SPLITS_V2)
def test_no_repair_bin_exceeds_ten_percent_of_a_full_split(split):
    draws = _draws(split, T.FULL_COUNTS[split])
    share = Counter(tuple(sorted(map(F.bin_of, fs))) for fs in draws)
    assert max(share.values()) / len(draws) <= 0.10, share


def test_seed_ranges_are_disjoint_across_splits():
    bases = sorted(T.SEED_BASES.values())
    assert all(b - a >= 10_000_000 for a, b in zip(bases, bases[1:]))
    assert max(T.FULL_COUNTS.values()) * T.SEED_STRIDE < 10_000_000
    assert set(T.FULL_COUNTS) == set(T.SPLITS_V2) == set(T.SEED_BASES)


def test_sample_tickets_have_unique_ids_and_scenario_seeds(v2_sample):
    ids = [r["ticket_id"] for r in v2_sample.values()]
    assert len(set(ids)) == len(ids)
    seeds = [s["seed"] for r in v2_sample.values() for s in r["hidden_scenarios"]]
    assert len(set(seeds)) == len(seeds)


def test_build_is_deterministic_and_shards_match_the_full_build():
    a = T.build_ticket_v2("dev", 2)
    b = T.build_ticket_v2("dev", 2)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    full = T.build_split("dev", n=3)
    shard0 = T.build_split("dev", n=3, shard=0, n_shards=2)
    assert [t["ticket_id"] for t in shard0] == [full[0]["ticket_id"], full[2]["ticket_id"]]
    assert json.dumps(shard0[1], sort_keys=True) == json.dumps(full[2], sort_keys=True)


def test_private_split_needs_a_secret_that_is_not_in_the_repo(monkeypatch):
    monkeypatch.delenv("BOOM_PRIVATE_SEED", raising=False)
    with pytest.raises(T.TicketBuildError):
        T._seed_base("private_test", None)
    assert T._seed_base("private_test", "a") != T._seed_base("private_test", "b")
    assert T._seed_base("private_test", "a") >= T.SEED_BASES["private_test"]


def test_merge_refuses_incomplete_shards(tmp_path):
    (tmp_path / "dev.shard000-of-001.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(T.TicketBuildError, match="missing"):
        T.merge_shards(tmp_path, "dev", 1, scale=0.01)
    assert not (tmp_path / "dev.jsonl").exists()


def test_split_counts_scale():
    full = T.split_counts(1.0)
    assert full["train"] == 5000 and full["test_unseen_combo"] == 300 and full["private_test"] == 400
    assert all(v >= 4 for v in T.split_counts(0.001).values())


@pytest.mark.parametrize("split", T.SPLITS_V2)
def test_constant_answer_floor_is_the_largest_repair_bin_and_at_most_ten_percent(split):
    """Each repair bin has one fixed reference repair, so the best constant answer scores the largest bin share.
    The leaderboard prints it as the chance floor (3B greedy scored exactly this by always restoring u_ff)."""
    from roihu_rlvr_robotics.benchmark import constant_answer_floor

    tickets = {i: {"fault_labels": fs} for i, fs in enumerate(_draws(split, T.FULL_COUNTS[split]))}
    floor = constant_answer_floor(tickets)
    share = Counter("+".join(sorted(map(F.bin_of, fs))) for fs in (t["fault_labels"] for t in tickets.values()))
    assert floor["share"] == max(share.values()) / len(tickets) <= 0.10
    assert floor["n_bins"] == len(share)
