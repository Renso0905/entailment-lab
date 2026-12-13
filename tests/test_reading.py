"""Tests for VB-MAPP Reading Level 3A (uppercase) and Level 3B (lowercase) letter LD benchmark."""

from __future__ import annotations

from dataclasses import replace

import pytest

from entailment_lab.reading import (
    READING_LETTERS,
    READING_RUNG_SPECS,
    ReadingOracleAgent,
    ReadingRandomAgent,
    ReadingRung,
    UppercaseOnlyAgent,
    assert_reading_disjoint,
    build_reading_suite,
    evaluate_reading,
    format_reading_report,
)


def test_reading_alphabet_bank_and_structure() -> None:
    assert len(READING_LETTERS) == 26
    assert len({it.uppercase for it in READING_LETTERS}) == 26
    assert len({it.lowercase for it in READING_LETTERS}) == 26
    assert len({it.spoken_name for it in READING_LETTERS}) == 26

    suite = build_reading_suite(seed=42, trials_per_letter=5, brief_teach_count=6)
    assert len(suite.word_prediction_corpus) == 26 * 3
    assert len(suite.teach_letters) == 6
    assert len(READING_RUNG_SPECS) == 2

    for spec in READING_RUNG_SPECS:
        episodes = suite.eval_rungs[spec.rung]
        assert len(episodes) == 10 * 5
        assert len({ep.item_id for ep in episodes}) == 10
        target_positions: set[int] = set()
        for ep in episodes:
            assert len(ep.choices) == 5
            assert len(set(ep.choices)) == 5
            assert ep.choices[ep.target_index] == ep.target_letter
            target_positions.add(ep.target_index)
            if spec.letter_case == "uppercase":
                assert all(ch.isupper() and len(ch) == 1 for ch in ep.choices)
                # Spoken name cue body must not leak the literal uppercase glyph.
                cue_body = ep.prompt.splitlines()[1].split("CUE: Find ", maxsplit=1)[1]
                assert ep.target_letter not in cue_body
            else:
                assert all(ch.islower() and len(ch) == 1 for ch in ep.choices)
        assert len(target_positions) >= 4


def test_reading_disjointness_guard() -> None:
    suite = build_reading_suite(seed=11, trials_per_letter=5, brief_teach_count=6)
    assert_reading_disjoint(suite)

    leaked_ep = replace(suite.eval_rungs[ReadingRung.LEVEL_3A][0], item_id=suite.teach_letters[0].item_id)
    leaked_rungs = dict(suite.eval_rungs)
    leaked_rungs[ReadingRung.LEVEL_3A] = (leaked_ep, *suite.eval_rungs[ReadingRung.LEVEL_3A][1:])
    leaked_suite = replace(suite, eval_rungs=leaked_rungs)
    with pytest.raises(AssertionError, match="leaked into level_3a"):
        assert_reading_disjoint(leaked_suite)


def test_reading_mastery_scoring() -> None:
    suite = build_reading_suite(seed=77, trials_per_letter=5, brief_teach_count=6)

    oracle = evaluate_reading(ReadingOracleAgent(), suite, agent_name="oracle")
    assert oracle.passed_rungs == 2
    assert oracle.highest_rung_passed == ReadingRung.LEVEL_3B
    assert oracle.overall_trial_accuracy == pytest.approx(1.0)

    rand = evaluate_reading(ReadingRandomAgent(seed=123), suite, agent_name="random")
    assert rand.passed_rungs == 0
    assert rand.highest_rung_passed is None

    upper_only = evaluate_reading(UppercaseOnlyAgent(seed=456), suite, agent_name="upper_only")
    assert upper_only.passed_rungs == 1
    assert upper_only.highest_rung_passed == ReadingRung.LEVEL_3A
    by_rung = {r.rung: r for r in upper_only.rungs}
    assert by_rung[ReadingRung.LEVEL_3A].passed
    assert not by_rung[ReadingRung.LEVEL_3B].passed

    summary = format_reading_report(oracle)
    assert "Reading Report — oracle" in summary
    assert "level_3a" in summary
    assert "level_3b" in summary
