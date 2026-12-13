"""Comprehensive tests for the VB-MAPP Intraverbal 8-rung (Levels 2A-3D) generative benchmark."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from entailment_lab.intraverbal import (
    INTRAVERBAL_RUNG_SPECS,
    LEVEL_2A_FILL_INS,
    LEVEL_2B_FILL_INS,
    LEVEL_2C_WHAT_QUESTIONS,
    LEVEL_2D_WHO_WHERE_QUESTIONS,
    LEVEL_3A_ACCUMULATED,
    LEVEL_3B_PASSAGES,
    LEVEL_3C_EVENTS,
    LEVEL_3D_TOPICS,
    FillInOnlyAgent,
    IntraverbalEmptyAgent,
    IntraverbalOracleAgent,
    IntraverbalRung,
    ShortDescriptionAgent,
    assert_intraverbal_disjoint,
    build_intraverbal_suite,
    evaluate_intraverbal,
    format_intraverbal_report,
    score_intraverbal_response,
)


def test_intraverbal_banks_integrity_non_personal_and_lengths() -> None:
    assert len(LEVEL_2A_FILL_INS) >= 14
    assert len(LEVEL_2B_FILL_INS) >= 30
    assert len(LEVEL_2C_WHAT_QUESTIONS) >= 30
    assert len(LEVEL_2D_WHO_WHERE_QUESTIONS) >= 30
    assert len(LEVEL_3A_ACCUMULATED) >= 325
    assert len(LEVEL_3B_PASSAGES) >= 30
    assert len(LEVEL_3C_EVENTS) >= 30
    assert len(LEVEL_3D_TOPICS) >= 12

    # Level 2D & 3D must be strictly non-personal (no "your friend", "your mom", "your house", etc.).
    personal_re = re.compile(r"\b(your|my|you live|your name|your mom|your dad|your friend)\b", re.IGNORECASE)
    for qa in LEVEL_2D_WHO_WHERE_QUESTIONS:
        assert not personal_re.search(qa.prompt_text), f"Personal phrasing in 2D: {qa.prompt_text}"
        assert qa.category in {"who", "where"}
    for topic in LEVEL_3D_TOPICS:
        assert len(topic.questions) == 4
        assert len({q[1] for q in topic.questions}) >= 3
        for _, _, q_text, _ in topic.questions:
            assert not personal_re.search(q_text), f"Personal phrasing in 3D: {q_text}"

    # Level 3B: every short book passage MUST be >= 15 words with 2 distinct questions.
    for p in LEVEL_3B_PASSAGES:
        assert len(p.passage.split()) >= 15, f"Passage too short (<15 words): {p.passage_id}"
        assert len(p.questions) == 2
        assert p.questions[0][1] != p.questions[1][1]

    # Level 3C: every reference description MUST be >= 8 words and pass concept coverage.
    for ev in LEVEL_3C_EVENTS:
        assert len(ev.reference_description.split()) >= 8, f"Reference description <8 words: {ev.event_id}"

    # Level 3A category questions accept genuine everyday English synonyms.
    by_id = {qa.item_id: qa for qa in LEVEL_3A_ACCUMULATED}
    assert "fruit" in by_id["iv3a_cls_apple"].acceptable_answers
    assert "furniture" in by_id["iv3a_cls_chair"].acceptable_answers
    assert {"person", "profession", "job"} <= set(by_id["iv3a_cls_doctor"].acceptable_answers)
    assert "beverage" in by_id["iv3a_cls_water"].acceptable_answers
    assert "footwear" in by_id["iv3a_cls_boots"].acceptable_answers


def test_intraverbal_eight_rungs_structure_and_counts() -> None:
    suite = build_intraverbal_suite(seed=42)
    assert len(INTRAVERBAL_RUNG_SPECS) == 8
    assert len(suite.word_prediction_corpus) >= 500

    expected_counts = {
        IntraverbalRung.LEVEL_2A: (10, 10),
        IntraverbalRung.LEVEL_2B: (25, 25),
        IntraverbalRung.LEVEL_2C: (25, 25),
        IntraverbalRung.LEVEL_2D: (25, 25),
        IntraverbalRung.LEVEL_3A: (300, 300),
        IntraverbalRung.LEVEL_3B: (25, 50),  # 25 passages x 2 questions
        IntraverbalRung.LEVEL_3C: (25, 25),
        IntraverbalRung.LEVEL_3D: (10, 40),  # 10 topics x 4 rotating WH questions
    }
    for rung, (distinct_items, total_eps) in expected_counts.items():
        eps = suite.eval_rungs[rung]
        assert len(eps) == total_eps, f"Unexpected episode count for {rung}"
        assert len({ep.item_id for ep in eps}) == distinct_items

    # Level 2D includes both who and where questions.
    assert {ep.wh_word for ep in suite.eval_rungs[IntraverbalRung.LEVEL_2D]} == {"who", "where"}

    # Level 3A has 300 unique intraverbal prompts.
    assert len({ep.prompt for ep in suite.eval_rungs[IntraverbalRung.LEVEL_3A]}) == 300

    # Level 3B passages all >= 15 words.
    for ep in suite.eval_rungs[IntraverbalRung.LEVEL_3B]:
        assert ep.passage_word_count is not None and ep.passage_word_count >= 15

    # Level 3D: each of 10 topics has 4 rotating WH questions.
    by_topic: dict[str, set[str]] = {}
    for ep in suite.eval_rungs[IntraverbalRung.LEVEL_3D]:
        by_topic.setdefault(ep.item_id, set()).add(ep.cue_id)
    assert len(by_topic) == 10
    assert all(len(cues) == 4 for cues in by_topic.values())


def test_intraverbal_disjointness_guard() -> None:
    suite = build_intraverbal_suite(seed=13)
    assert_intraverbal_disjoint(suite)

    leaked_id = next(iter(suite.teach_item_ids))
    leaked_ep = replace(suite.eval_rungs[IntraverbalRung.LEVEL_3A][0], item_id=leaked_id)
    leaked_rungs = dict(suite.eval_rungs)
    leaked_rungs[IntraverbalRung.LEVEL_3A] = (leaked_ep, *suite.eval_rungs[IntraverbalRung.LEVEL_3A][1:])
    with pytest.raises(AssertionError, match="leaked into level_3a"):
        assert_intraverbal_disjoint(replace(suite, eval_rungs=leaked_rungs))


def test_intraverbal_scoring_rules_and_reference_agents() -> None:
    suite = build_intraverbal_suite(seed=99)

    # Anti-spam & semantic guards on Level 3C descriptions.
    ev_ep = suite.eval_rungs[IntraverbalRung.LEVEL_3C][0]
    assert score_intraverbal_response(ev_ep, ev_ep.reference_answer)
    # Too short (< 8 words) fails.
    assert not score_intraverbal_response(ev_ep, " ".join(ev_ep.reference_answer.split()[:5]))
    # Repeated word spam fails lexical diversity guard.
    first_kw = ev_ep.required_concept_groups[0][0]
    assert not score_intraverbal_response(ev_ep, " ".join([first_kw] * 10))
    # 10 unrelated words fail semantic coverage.
    assert not score_intraverbal_response(ev_ep, "alpha beta gamma delta epsilon zeta eta theta iota kappa")

    # Oracle passes all 8/8 rungs.
    oracle = evaluate_intraverbal(IntraverbalOracleAgent(), suite, agent_name="oracle")
    assert oracle.passed_rungs == 8
    assert oracle.highest_rung_passed == IntraverbalRung.LEVEL_3D
    assert oracle.overall_trial_accuracy == pytest.approx(1.0)
    for r in oracle.rungs:
        assert r.passed
        assert r.mastered_items == r.target_items

    # Empty baseline passes 0/8 rungs.
    empty = evaluate_intraverbal(IntraverbalEmptyAgent(), suite, agent_name="empty")
    assert empty.passed_rungs == 0
    assert empty.highest_rung_passed is None
    assert empty.overall_trial_accuracy == pytest.approx(0.0)

    # FillInOnlyAgent passes 2A and 2B, fails 2C-3D.
    fill_only = evaluate_intraverbal(FillInOnlyAgent(), suite, agent_name="fill_only")
    assert fill_only.passed_rungs == 2
    assert fill_only.highest_rung_passed == IntraverbalRung.LEVEL_2B

    # ShortDescriptionAgent fails ONLY Level 3C (7/8 rungs passed).
    short_desc = evaluate_intraverbal(ShortDescriptionAgent(), suite, agent_name="short_desc")
    assert short_desc.passed_rungs == 7
    by_rung = {r.rung: r for r in short_desc.rungs}
    assert not by_rung[IntraverbalRung.LEVEL_3C].passed
    assert by_rung[IntraverbalRung.LEVEL_3C].avg_response_words < 8.0

    summary = format_intraverbal_report(oracle)
    assert "Intraverbal Report — oracle" in summary
    assert "level_2a" in summary
    assert "level_3d" in summary
