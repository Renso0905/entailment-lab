"""Rung mastery counts distinct mastered items, cues within items, and sorting categories."""

import pytest

from entailment_lab.lrffc import LrffcRung, build_lrffc_suite, evaluate_lrffc
from entailment_lab.mastery import passes_rung
from entailment_lab.vpmts.sorting import OracleSortAgent, build_vpmts_sorting_suite, evaluate_vpmts_sorting


@pytest.mark.parametrize(
    ("mastered", "total", "expected"),
    [
        (0, 0, False),
        (0, 5, False),
        (4, 5, True),
        (19, 25, False),
        (20, 25, True),
        (6, 8, False),
        (7, 8, True),
    ],
)
def test_inclusive_rung_threshold(mastered, total, expected):
    assert passes_rung(mastered, total) is expected


@pytest.mark.parametrize(("n_missed", "passed"), [(5, True), (6, False)])
def test_multi_cue_item_requires_mastery_of_every_cue(n_missed, passed):
    suite = build_lrffc_suite(trials_per_item=1)
    rung = LrffcRung.LEVEL_2D
    first_cues = {}
    for ep in suite.eval_rungs[rung]:
        first_cues.setdefault(ep.item_id, ep.cue_id)
    missed_cues = set(list(first_cues.items())[:n_missed])

    class MissOneCuePerItem:
        def select_choice(self, episode):
            if episode.rung == rung and (episode.item_id, episode.cue_id) in missed_cues:
                return (episode.target_index + 1) % len(episode.choices)
            return episode.target_index

    report = evaluate_lrffc(MissOneCuePerItem(), suite)
    result = next(r for r in report.rungs if r.rung == rung)
    assert report.rung_mastery_threshold == 0.80
    assert result.trial_accuracy > 0.90
    assert result.mastered_items == 25 - n_missed
    assert result.passed is passed


@pytest.mark.parametrize(("second_pile", "expected_mastered"), [(2, 4), (1, 3)])
def test_sorting_counts_mastered_categories(second_pile, expected_mastered):
    class SwapTwoPairs(OracleSortAgent):
        def sort_items(self, episode):
            piles = [sorted(group) for group in super().sort_items(episode)]
            for index, other in enumerate((1, second_pile)):
                piles[0][index], piles[other][index] = piles[other][index], piles[0][index]
            return tuple(tuple(pile) for pile in piles)

    suite = build_vpmts_sorting_suite(num_trials=1)
    result = evaluate_vpmts_sorting(SwapTwoPairs(), suite).rungs[0]
    assert result.overall_item_accuracy == 21 / 25
    assert result.mastered_categories == expected_mastered
    assert result.passed == (expected_mastered == 4)
