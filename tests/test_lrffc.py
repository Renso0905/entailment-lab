"""Comprehensive tests for the VB-MAPP LRFFC 4-rung benchmark, 3 format modes, and mastery scorer."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from entailment_lab.lrffc import (
    LRFFC_ITEMS,
    LRFFC_RUNG_SPECS,
    ClassOnlyAgent,
    FfcType,
    FoodDrinkOnlyAgent,
    LrffcFormatMode,
    LrffcOracleAgent,
    LrffcRandomAgent,
    LrffcRung,
    PresentationStyle,
    assert_lrffc_disjoint,
    build_all_lrffc_suites,
    build_lrffc_suite,
    evaluate_lrffc,
    format_lrffc_report,
)


def test_lrffc_item_bank_integrity_and_corpus_coverage() -> None:
    assert len(LRFFC_ITEMS) == 64
    item_ids = {item.item_id for item in LRFFC_ITEMS}
    words = {item.word for item in LRFFC_ITEMS}
    domains = {item.domain for item in LRFFC_ITEMS}

    assert len(item_ids) == 64
    assert len(words) == 64
    assert domains == {"food", "drink", "animals", "people", "vehicles", "tools", "clothing", "household"}

    foods = [it for it in LRFFC_ITEMS if it.domain == "food"]
    drinks = [it for it in LRFFC_ITEMS if it.domain == "drink"]
    assert len(foods) == 8
    assert len(drinks) == 8

    fill_in_types: set[FfcType] = set()
    wh_words: set[str] = set()

    for item in LRFFC_ITEMS:
        if item.domain == "food":
            assert item.consumable_cue is not None
            assert item.consumable_cue.text == "You eat ..."
            assert {"food", "drink", "consumable"} <= item.consumable_cue.conflict_tags
        elif item.domain == "drink":
            assert item.consumable_cue is not None
            assert item.consumable_cue.text == "You drink ..."
            assert {"food", "drink", "consumable"} <= item.consumable_cue.conflict_tags
        else:
            assert item.consumable_cue is None

        assert "..." in item.fill_in_cue.text
        fill_in_types.add(item.fill_in_cue.ffc_type)

        assert item.wh_cue.text.endswith("?")
        assert item.wh_cue.wh_word in {"what", "which", "who"}
        wh_words.add(item.wh_cue.wh_word)

        assert item.class_cue.ffc_type == FfcType.CLASS
        assert item.function_cue.ffc_type == FfcType.FUNCTION
        assert item.feature_cue.ffc_type == FfcType.FEATURE
        assert len({item.class_cue.text, item.function_cue.text, item.feature_cue.text}) == 3

        for cue in (item.fill_in_cue, item.wh_cue, item.class_cue, item.function_cue, item.feature_cue):
            assert cue.conflict_tags, f"Missing conflict_tags on {item.item_id} / {cue.text}"
            assert cue.conflict_tags <= item.tags, (
                f"Cue conflict_tags {cue.conflict_tags} not subset of item.tags on {item.item_id}"
            )

        assert len(item.sentences) >= 3
        joined = " ".join(item.sentences)
        assert re.search(rf"\b{re.escape(item.word)}\b", joined)

    assert fill_in_types == {FfcType.FUNCTION, FfcType.FEATURE, FfcType.CLASS}
    assert wh_words == {"what", "which", "who"}


def test_lrffc_rungs_structure_unambiguity_and_vb_mapp_rules() -> None:
    suites = build_all_lrffc_suites(seed=42, trials_per_item=5, brief_teach_count=10)
    assert set(suites.keys()) == {
        LrffcFormatMode.CLEAN_ONLY,
        LrffcFormatMode.PROGRESSIVE_ARRAY,
        LrffcFormatMode.PROGRESSIVE_WITH_BOOK,
    }
    assert len(LRFFC_RUNG_SPECS) == 4

    by_word = {item.word: item for item in LRFFC_ITEMS}
    expected_specs = {
        LrffcRung.LEVEL_2A: (5, 5, 1),
        LrffcRung.LEVEL_2B: (25, 8, 1),
        LrffcRung.LEVEL_2C: (25, 10, 1),
        LrffcRung.LEVEL_2D: (25, 10, 3),
    }

    for mode, suite in suites.items():
        assert suite.format_mode == mode
        assert len(suite.word_prediction_corpus) == 64 * 3
        assert len(suite.teach_items) == 10

        for spec in LRFFC_RUNG_SPECS:
            target_items, array_size, cues_per_item = expected_specs[spec.rung]
            assert (spec.target_items, spec.array_size, spec.cues_per_item) == (
                target_items,
                array_size,
                cues_per_item,
            )
            episodes = suite.eval_rungs[spec.rung]
            assert len(episodes) == target_items * cues_per_item * 5
            distinct_items = {ep.item_id for ep in episodes}
            assert len(distinct_items) == target_items

            target_positions: set[int] = set()
            for ep in episodes:
                assert len(ep.choices) == array_size
                assert len(set(ep.choices)) == array_size
                assert ep.choices[ep.target_index] == ep.target_word
                target_positions.add(ep.target_index)

                # Unambiguity invariant: target overlaps conflict_tags; zero distractors overlap.
                target_item = by_word[ep.target_word]
                assert target_item.tags & ep.conflict_tags
                for idx, choice_word in enumerate(ep.choices):
                    if idx == ep.target_index:
                        continue
                    distractor_item = by_word[choice_word]
                    assert distractor_item.tags.isdisjoint(ep.conflict_tags), (
                        f"Ambiguous distractor '{choice_word}' for cue '{ep.cue_text}' ({ep.rung})"
                    )

            assert len(target_positions) >= min(array_size, 4)

        # Level 2A: both "You eat ..." and "You drink ..." present, 4 non-food/non-drink distractors.
        l2a_eps = suite.eval_rungs[LrffcRung.LEVEL_2A]
        l2a_cues = {ep.cue_text for ep in l2a_eps}
        assert l2a_cues == {"You eat ...", "You drink ..."}
        for ep in l2a_eps:
            assert by_word[ep.target_word].domain in {"food", "drink"}
            for idx, word in enumerate(ep.choices):
                if idx != ep.target_index:
                    assert by_word[word].domain not in {"food", "drink"}

        # Level 2B: fill-in statements cover Function, Feature, and Class.
        l2b_eps = suite.eval_rungs[LrffcRung.LEVEL_2B]
        assert {ep.ffc_type for ep in l2b_eps} == {FfcType.FUNCTION, FfcType.FEATURE, FfcType.CLASS}
        assert all("..." in ep.cue_text for ep in l2b_eps)

        # Level 2C: verb-noun questions cover what, which, and who.
        l2c_eps = suite.eval_rungs[LrffcRung.LEVEL_2C]
        assert {ep.wh_word for ep in l2c_eps} == {"what", "which", "who"}
        assert all(ep.cue_text.endswith("?") for ep in l2c_eps)

        # Level 2D: every one of the 25 items has 3 independent statements (class, function, feature).
        l2d_eps = suite.eval_rungs[LrffcRung.LEVEL_2D]
        cues_by_item: dict[str, dict[str, int]] = {}
        for ep in l2d_eps:
            item_map = cues_by_item.setdefault(ep.item_id, {})
            item_map[ep.cue_id] = item_map.get(ep.cue_id, 0) + 1
        assert len(cues_by_item) == 25
        for item_id, counts in cues_by_item.items():
            assert counts == {"class": 5, "function": 5, "feature": 5}, f"Bad 2D cue counts for {item_id}"


def test_all_three_format_modes_and_presentations() -> None:
    suites = build_all_lrffc_suites(seed=17, trials_per_item=5, brief_teach_count=10)

    # 1. CLEAN_ONLY: clean numbered arrays on every rung.
    clean_suite = suites[LrffcFormatMode.CLEAN_ONLY]
    for rung, episodes in clean_suite.eval_rungs.items():
        for ep in episodes:
            assert ep.presentation == PresentationStyle.CLEAN, f"Expected CLEAN on {rung}"
            body = ep.prompt.split("ARRAY:\n", maxsplit=1)[1].split("\nANSWER:", maxsplit=1)[0]
            rows = body.splitlines()
            assert len(rows) == len(ep.choices)
            for idx, row in enumerate(rows):
                assert row == f"{idx + 1}. {ep.choices[idx]}"

    # 2. PROGRESSIVE_ARRAY: clean in 2A/2B, messy in 2C/2D (no book passages).
    prog_arr = suites[LrffcFormatMode.PROGRESSIVE_ARRAY]
    for rung in (LrffcRung.LEVEL_2A, LrffcRung.LEVEL_2B):
        assert {ep.presentation for ep in prog_arr.eval_rungs[rung]} == {PresentationStyle.CLEAN}
    for rung in (LrffcRung.LEVEL_2C, LrffcRung.LEVEL_2D):
        assert {ep.presentation for ep in prog_arr.eval_rungs[rung]} == {PresentationStyle.MESSY}
        for ep in prog_arr.eval_rungs[rung]:
            body = ep.prompt.split("ARRAY:\n", maxsplit=1)[1].split("\nANSWER:", maxsplit=1)[0]
            assert not re.match(r"^1\.\s", body)
            for choice in ep.choices:
                assert choice in body

    # 3. PROGRESSIVE_WITH_BOOK: clean in 2A/2B, mix of messy + neutral book passages in 2C, messy in 2D.
    prog_book = suites[LrffcFormatMode.PROGRESSIVE_WITH_BOOK]
    for rung in (LrffcRung.LEVEL_2A, LrffcRung.LEVEL_2B):
        assert {ep.presentation for ep in prog_book.eval_rungs[rung]} == {PresentationStyle.CLEAN}
    assert {ep.presentation for ep in prog_book.eval_rungs[LrffcRung.LEVEL_2C]} == {
        PresentationStyle.MESSY,
        PresentationStyle.PASSAGE,
    }
    assert {ep.presentation for ep in prog_book.eval_rungs[LrffcRung.LEVEL_2D]} == {PresentationStyle.MESSY}

    passage_eps = [
        ep for ep in prog_book.eval_rungs[LrffcRung.LEVEL_2C] if ep.presentation == PresentationStyle.PASSAGE
    ]
    assert len(passage_eps) > 0
    for ep in passage_eps:
        assert "PASSAGE:\n" in ep.prompt
        body = ep.prompt.split("PASSAGE:\n", maxsplit=1)[1].split("\nANSWER:", maxsplit=1)[0]
        assert not re.match(r"^1\.\s", body)
        for choice in ep.choices:
            assert re.search(rf"\b{re.escape(choice)}\b", body), f"Choice '{choice}' missing from passage"


def test_lrffc_strict_zero_leakage_disjointness_guard() -> None:
    for mode in LrffcFormatMode:
        suite = build_lrffc_suite(seed=13, trials_per_item=5, brief_teach_count=10, format_mode=mode)
        assert_lrffc_disjoint(suite)
        teach_ids = {item.item_id for item in suite.teach_items}
        for rung, episodes in suite.eval_rungs.items():
            eval_ids = {ep.item_id for ep in episodes}
            assert teach_ids.isdisjoint(eval_ids), f"Teaching item leaked into {rung} ({mode})"

    # Negative test: injecting a taught item into Level 2D must fail assert_lrffc_disjoint.
    suite = build_lrffc_suite(seed=13, trials_per_item=5, brief_teach_count=10)
    leaked_ep = replace(suite.eval_rungs[LrffcRung.LEVEL_2D][0], item_id=suite.teach_items[0].item_id)
    leaked_rungs = dict(suite.eval_rungs)
    leaked_rungs[LrffcRung.LEVEL_2D] = (leaked_ep, *suite.eval_rungs[LrffcRung.LEVEL_2D][1:])
    leaked_suite = replace(suite, eval_rungs=leaked_rungs)
    with pytest.raises(AssertionError, match="leaked into LRFFC level_2d"):
        assert_lrffc_disjoint(leaked_suite)


def test_lrffc_mastery_scoring_oracle_random_food_drink_and_class_only() -> None:
    suites = build_all_lrffc_suites(seed=99, trials_per_item=5, brief_teach_count=10)

    # Oracle passes 4/4 rungs across all three format modes.
    for mode, suite in suites.items():
        oracle_report = evaluate_lrffc(LrffcOracleAgent(), suite, agent_name="oracle")
        assert oracle_report.format_mode == mode
        assert oracle_report.passed_rungs == 4
        assert oracle_report.highest_rung_passed == LrffcRung.LEVEL_2D
        assert oracle_report.overall_trial_accuracy == pytest.approx(1.0)
        for r in oracle_report.rungs:
            assert r.passed
            assert r.mastered_items == r.target_items

    default_suite = suites[LrffcFormatMode.PROGRESSIVE_WITH_BOOK]

    # Chance-level random baseline passes 0/4 rungs.
    random_report = evaluate_lrffc(LrffcRandomAgent(seed=123), default_suite, agent_name="random")
    assert random_report.passed_rungs == 0
    assert random_report.highest_rung_passed is None
    assert random_report.overall_trial_accuracy < 0.25

    # Food/drink-only baseline passes Level 2A and fails 2B, 2C, 2D.
    fd_report = evaluate_lrffc(FoodDrinkOnlyAgent(seed=456), default_suite, agent_name="food_drink_only")
    fd_by_rung = {r.rung: r for r in fd_report.rungs}
    assert fd_by_rung[LrffcRung.LEVEL_2A].passed
    assert fd_by_rung[LrffcRung.LEVEL_2A].mastered_items == 5
    for higher in (LrffcRung.LEVEL_2B, LrffcRung.LEVEL_2C, LrffcRung.LEVEL_2D):
        assert not fd_by_rung[higher].passed

    # Class-only baseline masters Class statements (100%) in 2D, yet fails 2D because Function & Feature fail.
    cls_report = evaluate_lrffc(ClassOnlyAgent(seed=789), default_suite, agent_name="class_only")
    cls_by_rung = {r.rung: r for r in cls_report.rungs}
    l2d = cls_by_rung[LrffcRung.LEVEL_2D]
    assert l2d.accuracy_by_ffc[FfcType.CLASS] == pytest.approx(1.0)
    assert l2d.accuracy_by_ffc[FfcType.FUNCTION] < 0.30
    assert l2d.accuracy_by_ffc[FfcType.FEATURE] < 0.30
    assert not l2d.passed
    assert l2d.mastered_items == 0

    # Level 2C in PROGRESSIVE_WITH_BOOK reports accuracy for both MESSY and PASSAGE presentations.
    oracle_default = evaluate_lrffc(LrffcOracleAgent(), default_suite, agent_name="oracle")
    l2c_oracle = {r.rung: r for r in oracle_default.rungs}[LrffcRung.LEVEL_2C]
    assert set(l2c_oracle.accuracy_by_presentation.keys()) == {PresentationStyle.MESSY, PresentationStyle.PASSAGE}
    assert l2c_oracle.accuracy_by_presentation[PresentationStyle.MESSY] == pytest.approx(1.0)
    assert l2c_oracle.accuracy_by_presentation[PresentationStyle.PASSAGE] == pytest.approx(1.0)

    summary = format_lrffc_report(oracle_default)
    assert "LRFFC Report — oracle [progressive_with_book]" in summary
    assert "level_2a" in summary
    assert "level_2d" in summary
