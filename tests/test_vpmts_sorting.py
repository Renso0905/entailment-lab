"""Tests for VB-MAPP VP-MTS Level 3A (5x5), 3B (8x5), and 3C (10x8) unmodeled category sorting."""

from __future__ import annotations

import itertools
from dataclasses import replace

import pytest

from entailment_lab.vpmts.sorting import (
    VPMTS_SORT_CONCEPTS,
    VPMTS_SORT_RUNG_SPECS,
    Level3AOnlySortAgent,
    OracleSortAgent,
    RandomSortAgent,
    VpmtsSortRung,
    _best_partition_match,
    assert_vpmts_sorting_disjoint,
    build_vpmts_sorting_suite,
    evaluate_vpmts_sorting,
    format_vpmts_sorting_report,
)


def test_sorting_concept_bank_and_three_rungs_structure() -> None:
    assert len(VPMTS_SORT_CONCEPTS) == 100
    assert len({c.word for c in VPMTS_SORT_CONCEPTS}) == 100
    categories = {c.category for c in VPMTS_SORT_CONCEPTS}
    assert len(categories) == 10
    assert {"animals", "clothing", "furniture"} <= categories

    suite = build_vpmts_sorting_suite(seed=42, num_trials=5)
    assert len(suite.word_prediction_corpus) == 100 * 2
    assert len(suite.teach_items) == 20
    assert len(VPMTS_SORT_RUNG_SPECS) == 3

    expected = {
        VpmtsSortRung.LEVEL_3A: (5, 5, 25),
        VpmtsSortRung.LEVEL_3B: (8, 5, 40),
        VpmtsSortRung.LEVEL_3C: (10, 8, 80),
    }
    for spec in VPMTS_SORT_RUNG_SPECS:
        n_cats, per_cat, total_words = expected[spec.rung]
        assert (spec.num_categories, spec.items_per_category) == (n_cats, per_cat)
        episodes = suite.eval_rungs[spec.rung]
        assert len(episodes) == 5
        for ep in episodes:
            assert len(ep.categories) == n_cats
            assert {"animals", "clothing", "furniture"} <= set(ep.categories)
            assert len(ep.shuffled_words) == total_words
            assert len(set(ep.shuffled_words)) == total_words
            # Unmodeled: prompt must NOT leak category names as headers.
            for cat in ep.categories:
                assert cat not in ep.prompt
            for w in ep.shuffled_words:
                assert w in ep.prompt


def test_hungarian_matches_bruteforce_on_5x5() -> None:
    suite = build_vpmts_sorting_suite(seed=17, num_trials=2)
    ep = suite.eval_rungs[VpmtsSortRung.LEVEL_3A][0]
    true_groups = {cat: frozenset(w for w, c in ep.word_to_category.items() if c == cat) for cat in ep.categories}
    pred = RandomSortAgent(seed=77).sort_items(ep)

    hungarian_total, _ = _best_partition_match(pred, true_groups)
    cats = tuple(sorted(true_groups.keys()))
    brute_total = max(
        sum(len(pred[perm[i]] & true_groups[cats[i]]) for i in range(len(cats)))
        for perm in itertools.permutations(range(len(cats)))
    )
    assert hungarian_total == brute_total


def test_sorting_disjointness_guard() -> None:
    suite = build_vpmts_sorting_suite(seed=7, num_trials=5)
    assert_vpmts_sorting_disjoint(suite)

    leaked_ep = replace(
        suite.eval_rungs[VpmtsSortRung.LEVEL_3C][0],
        shuffled_words=(suite.teach_items[0].word, *suite.eval_rungs[VpmtsSortRung.LEVEL_3C][0].shuffled_words[1:]),
    )
    leaked_rungs = dict(suite.eval_rungs)
    leaked_rungs[VpmtsSortRung.LEVEL_3C] = (leaked_ep, *suite.eval_rungs[VpmtsSortRung.LEVEL_3C][1:])
    with pytest.raises(AssertionError, match="leaked into level_3c"):
        assert_vpmts_sorting_disjoint(replace(suite, eval_rungs=leaked_rungs))


def test_sorting_three_rungs_mastery_scoring() -> None:
    suite = build_vpmts_sorting_suite(seed=99, num_trials=5)

    oracle = evaluate_vpmts_sorting(OracleSortAgent(), suite, agent_name="oracle")
    assert oracle.passed_rungs == 3
    assert oracle.highest_rung_passed == VpmtsSortRung.LEVEL_3C
    assert oracle.overall_item_accuracy == pytest.approx(1.0)
    for r in oracle.rungs:
        assert r.passed
        assert r.mastered_categories == r.target_categories
        assert r.exact_trial_rate == pytest.approx(1.0)

    rand = evaluate_vpmts_sorting(RandomSortAgent(seed=123), suite, agent_name="random")
    assert rand.passed_rungs == 0
    assert rand.highest_rung_passed is None
    assert rand.overall_item_accuracy < 0.45

    l3a_only = evaluate_vpmts_sorting(Level3AOnlySortAgent(seed=456), suite, agent_name="l3a_only")
    assert l3a_only.passed_rungs == 1
    assert l3a_only.highest_rung_passed == VpmtsSortRung.LEVEL_3A
    by_rung = {r.rung: r for r in l3a_only.rungs}
    assert by_rung[VpmtsSortRung.LEVEL_3A].passed
    assert not by_rung[VpmtsSortRung.LEVEL_3B].passed
    assert not by_rung[VpmtsSortRung.LEVEL_3C].passed

    summary = format_vpmts_sorting_report(oracle)
    assert "VP-MTS Level 3 Sorting Report — oracle" in summary
    assert "level_3a" in summary
    assert "level_3b" in summary
    assert "level_3c" in summary
