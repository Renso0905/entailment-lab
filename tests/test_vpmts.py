"""Comprehensive tests for the VB-MAPP VP-MTS 6-rung matching benchmark and mastery scorer."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from entailment_lab.vpmts import (
    VPMTS_ITEMS,
    VPMTS_RUNG_SPECS,
    AlwaysNonIdenticalTrapAgent,
    IdenticalOnlyAgent,
    OracleAgent,
    RandomAgent,
    VpmtsRung,
    assert_vpmts_disjoint,
    build_vpmts_suite,
    evaluate_vpmts,
    format_vpmts_report,
)


def test_item_bank_integrity_and_word_prediction_coverage() -> None:
    assert len(VPMTS_ITEMS) == 60
    item_ids = {item.item_id for item in VPMTS_ITEMS}
    words = {item.word for item in VPMTS_ITEMS}
    match_words = {item.match_word for item in VPMTS_ITEMS}

    assert len(item_ids) == 60
    assert len(words) == 60
    assert len(match_words) == 60
    assert words.isdisjoint(match_words)

    for item in VPMTS_ITEMS:
        assert len(item.similar_distractors) == 3
        assert len(set(item.similar_distractors)) == 3
        assert item.word not in item.similar_distractors
        assert item.match_word not in item.similar_distractors
        assert len(item.sentences) >= 3
        joined = " ".join(item.sentences)
        assert item.word in joined
        assert item.match_word in joined


def test_vpmts_six_rungs_structure_shuffling_and_formatting() -> None:
    suite = build_vpmts_suite(seed=42, trials_per_item=5, brief_teach_count=10)
    assert len(suite.word_prediction_corpus) == 60 * 3
    assert len(suite.teach_identical_items) == 10
    assert len(suite.teach_non_identical_items) == 10

    expected_specs = {
        VpmtsRung.LEVEL_1: (10, "identical", 3, False, 0),
        VpmtsRung.LEVEL_2A: (25, "identical", 6, True, 0),
        VpmtsRung.LEVEL_2B: (10, "non_identical", 5, False, 0),
        VpmtsRung.LEVEL_2C: (25, "non_identical", 10, True, 0),
        VpmtsRung.LEVEL_2D: (25, "non_identical", 10, True, 1),
        VpmtsRung.LEVEL_3: (25, "non_identical", 10, True, 3),
    }
    assert len(VPMTS_RUNG_SPECS) == 6

    for spec in VPMTS_RUNG_SPECS:
        t_items, m_type, arr_sz, messy, n_sim = expected_specs[spec.rung]
        assert (spec.target_items, spec.match_type, spec.array_size, spec.messy, spec.num_similar) == (
            t_items,
            m_type,
            arr_sz,
            messy,
            n_sim,
        )
        episodes = suite.eval_rungs[spec.rung]
        assert len(episodes) == t_items * 5
        distinct_items = {ep.item_id for ep in episodes}
        assert len(distinct_items) == t_items

        target_positions: set[int] = set()
        for ep in episodes:
            assert len(ep.choices) == arr_sz
            assert len(set(ep.choices)) == arr_sz
            assert ep.choices[ep.target_index] == ep.target_word
            assert len(ep.similar_indices) == n_sim
            assert ep.target_index not in ep.similar_indices
            assert ep.messy is messy
            target_positions.add(ep.target_index)

            array_body = ep.prompt.split("ARRAY:\n", maxsplit=1)[1].split("\nANSWER:", maxsplit=1)[0]
            if not messy:
                # Clean arrays have neat numbered rows 1..N
                rows = array_body.splitlines()
                assert len(rows) == arr_sz
                for idx, row in enumerate(rows):
                    assert row == f"{idx + 1}. {ep.choices[idx]}"
            else:
                # Messy arrays remove numbered row order while preserving every choice word
                assert not re.match(r"^1\.\s", array_body)
                for choice in ep.choices:
                    assert choice in array_body

        # Always shuffled: target index must vary across array positions
        assert len(target_positions) >= min(arr_sz, 3)


def test_identical_priority_trap_is_present_and_enforced() -> None:
    suite = build_vpmts_suite(seed=7, trials_per_item=5, brief_teach_count=10)
    by_id = {item.item_id: item for item in VPMTS_ITEMS}

    for rung in (VpmtsRung.LEVEL_1, VpmtsRung.LEVEL_2A):
        for ep in suite.eval_rungs[rung]:
            item = by_id[ep.item_id]
            assert ep.identical_trap_index is not None
            assert ep.choices[ep.target_index] == item.word
            assert ep.choices[ep.identical_trap_index] == item.match_word
            assert ep.target_index != ep.identical_trap_index

    trap_report = evaluate_vpmts(AlwaysNonIdenticalTrapAgent(), suite, agent_name="trap_agent")
    by_rung = {r.rung: r for r in trap_report.rungs}
    assert not by_rung[VpmtsRung.LEVEL_1].passed
    assert not by_rung[VpmtsRung.LEVEL_2A].passed
    assert by_rung[VpmtsRung.LEVEL_1].identical_trap_error_rate == pytest.approx(1.0)
    assert by_rung[VpmtsRung.LEVEL_2A].identical_trap_error_rate == pytest.approx(1.0)


def test_strict_zero_leakage_disjointness_guard() -> None:
    suite = build_vpmts_suite(seed=13, trials_per_item=5, brief_teach_count=10)
    assert_vpmts_disjoint(suite)

    teach_ids = {item.item_id for item in suite.teach_non_identical_items}
    for rung, episodes in suite.eval_rungs.items():
        eval_ids = {ep.item_id for ep in episodes}
        assert teach_ids.isdisjoint(eval_ids), f"Teaching item leaked into {rung}!"

    # Negative test: injecting a taught item into Level 3 must fail assert_vpmts_disjoint
    leaked_ep = replace(suite.eval_rungs[VpmtsRung.LEVEL_3][0], item_id=suite.teach_non_identical_items[0].item_id)
    leaked_rungs = dict(suite.eval_rungs)
    leaked_rungs[VpmtsRung.LEVEL_3] = (leaked_ep, *suite.eval_rungs[VpmtsRung.LEVEL_3][1:])
    leaked_suite = replace(suite, eval_rungs=leaked_rungs)
    with pytest.raises(AssertionError, match="leaked into Level 3"):
        assert_vpmts_disjoint(leaked_suite)


def test_mastery_scoring_oracle_random_and_identical_only() -> None:
    suite = build_vpmts_suite(seed=99, trials_per_item=5, brief_teach_count=10)

    oracle_report = evaluate_vpmts(OracleAgent(), suite, agent_name="oracle")
    assert oracle_report.passed_rungs == 6
    assert oracle_report.highest_rung_passed == VpmtsRung.LEVEL_3
    assert oracle_report.overall_trial_accuracy == pytest.approx(1.0)
    for r in oracle_report.rungs:
        assert r.passed
        assert r.mastered_items == r.target_items

    random_report = evaluate_vpmts(RandomAgent(seed=123), suite, agent_name="random")
    assert random_report.passed_rungs == 0
    assert random_report.highest_rung_passed is None
    assert random_report.overall_trial_accuracy < 0.35

    id_only_report = evaluate_vpmts(IdenticalOnlyAgent(seed=456), suite, agent_name="identical_only")
    assert id_only_report.passed_rungs == 2
    assert id_only_report.highest_rung_passed == VpmtsRung.LEVEL_2A
    by_rung = {r.rung: r for r in id_only_report.rungs}
    assert by_rung[VpmtsRung.LEVEL_1].passed
    assert by_rung[VpmtsRung.LEVEL_2A].passed
    for non_id_rung in (VpmtsRung.LEVEL_2B, VpmtsRung.LEVEL_2C, VpmtsRung.LEVEL_2D, VpmtsRung.LEVEL_3):
        assert not by_rung[non_id_rung].passed

    summary = format_vpmts_report(oracle_report)
    assert "VP-MTS Report — oracle" in summary
    assert "level_3" in summary
