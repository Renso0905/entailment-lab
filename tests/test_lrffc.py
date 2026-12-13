"""Comprehensive tests for the VB-MAPP LRFFC 9-rung (2A-3F) benchmark, 3 format modes, and scorer."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from entailment_lab.lrffc import (
    LRFFC_ACCUMULATED_ITEMS,
    LRFFC_COMPOUND_ITEMS,
    LRFFC_ITEMS,
    LRFFC_RUNG_SPECS,
    LRFFC_TOPICS,
    ClassOnlyAgent,
    FfcType,
    FoodDrinkOnlyAgent,
    LrffcFormatMode,
    LrffcOracleAgent,
    LrffcRandomAgent,
    LrffcRung,
    PartialLureTrapAgent,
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
    assert domains == {"food", "drink", "animals", "people", "vehicles", "tools", "clothing", "furniture"}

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

    # Level 3 banks integrity: compound items, 28 topics, and 112 accumulated items.
    assert len(LRFFC_COMPOUND_ITEMS) == 30
    assert len({c.word for c in LRFFC_COMPOUND_ITEMS}) == 30
    for comp in LRFFC_COMPOUND_ITEMS:
        assert comp.comp2_cue.startswith("Find "), f"Expected direct selection cue on 3B: {comp.comp2_cue}"
        assert len(comp.comp2_required_tags) == 2
        assert len(comp.comp3_required_tags) == 3
        assert comp.comp2_required_tags <= comp.tags
        assert comp.comp3_required_tags <= comp.tags
        # Strictly unique conjunctions across all compound items.
        c2_matches = [other.word for other in LRFFC_COMPOUND_ITEMS if comp.comp2_required_tags <= other.tags]
        c3_matches = [other.word for other in LRFFC_COMPOUND_ITEMS if comp.comp3_required_tags <= other.tags]
        assert c2_matches == [comp.word], f"Non-unique 2-comp match for {comp.word}: {c2_matches}"
        assert c3_matches == [comp.word], f"Non-unique 3-comp match for {comp.word}: {c3_matches}"

    assert len(LRFFC_TOPICS) == 28
    assert len({t.topic_id for t in LRFFC_TOPICS}) == 28
    for topic in LRFFC_TOPICS:
        assert len(topic.questions) == 4
        assert len({q.target_word for q in topic.questions}) == 4

    assert len(LRFFC_ACCUMULATED_ITEMS) == 112
    assert len({a.word for a in LRFFC_ACCUMULATED_ITEMS}) == 112
    for acc in LRFFC_ACCUMULATED_ITEMS:
        assert len(acc.cues) == 10


def test_lrffc_rungs_structure_unambiguity_and_vb_mapp_rules() -> None:
    suites = build_all_lrffc_suites(seed=42, trials_per_item=5, brief_teach_count=10)
    assert set(suites.keys()) == {
        LrffcFormatMode.CLEAN_ONLY,
        LrffcFormatMode.PROGRESSIVE_ARRAY,
        LrffcFormatMode.PROGRESSIVE_WITH_BOOK,
    }
    assert len(LRFFC_RUNG_SPECS) == 9

    by_word = {item.word: item for item in LRFFC_ITEMS}
    comp_by_word = {item.word: item for item in LRFFC_COMPOUND_ITEMS}
    acc_by_word = {item.word: item for item in LRFFC_ACCUMULATED_ITEMS}

    expected_specs = {
        LrffcRung.LEVEL_2A: (5, 5, 1, 5),
        LrffcRung.LEVEL_2B: (25, 8, 1, 5),
        LrffcRung.LEVEL_2C: (25, 10, 1, 5),
        LrffcRung.LEVEL_2D: (25, 10, 3, 5),
        LrffcRung.LEVEL_3A: (25, 10, 1, 5),
        LrffcRung.LEVEL_3B: (25, 10, 1, 5),
        LrffcRung.LEVEL_3C: (25, 10, 1, 5),
        LrffcRung.LEVEL_3E: (25, 10, 4, 5),
        LrffcRung.LEVEL_3F: (1000, 10, 1, 1),
    }

    for mode, suite in suites.items():
        assert suite.format_mode == mode
        assert len(suite.teach_items) == 10

        for spec in LRFFC_RUNG_SPECS:
            target_items, array_size, cues_per_item, trials = expected_specs[spec.rung]
            assert (spec.target_items, spec.array_size, spec.cues_per_item) == (
                target_items,
                array_size,
                cues_per_item,
            )
            episodes = suite.eval_rungs[spec.rung]
            assert len(episodes) == target_items * cues_per_item * trials
            distinct_items = {ep.item_id for ep in episodes}
            assert len(distinct_items) == target_items

            target_positions: set[int] = set()
            for ep in episodes:
                assert len(ep.choices) == array_size
                assert len(set(ep.choices)) == array_size
                assert ep.choices[ep.target_index] == ep.target_word
                target_positions.add(ep.target_index)

                # Unambiguity verification per rung type.
                if spec.rung in (LrffcRung.LEVEL_2A, LrffcRung.LEVEL_2B, LrffcRung.LEVEL_2C, LrffcRung.LEVEL_2D):
                    assert by_word[ep.target_word].tags & ep.conflict_tags
                    for idx, cw in enumerate(ep.choices):
                        if idx != ep.target_index:
                            assert by_word[cw].tags.isdisjoint(ep.conflict_tags)
                elif spec.rung == LrffcRung.LEVEL_3A:
                    assert len(ep.similar_indices) == 3
                    assert ep.target_index not in ep.similar_indices
                    target_dom = by_word[ep.target_word].domain
                    for s_idx in ep.similar_indices:
                        assert by_word[ep.choices[s_idx]].domain == target_dom
                        assert by_word[ep.choices[s_idx]].tags.isdisjoint(ep.conflict_tags)
                elif spec.rung in (LrffcRung.LEVEL_3B, LrffcRung.LEVEL_3C):
                    assert ep.presentation == PresentationStyle.PASSAGE
                    assert len(ep.partial_match_indices) >= 1
                    assert ep.conflict_tags <= comp_by_word[ep.target_word].tags
                    for idx, cw in enumerate(ep.choices):
                        if idx != ep.target_index:
                            assert not (ep.conflict_tags <= comp_by_word[cw].tags)
                    for p_idx in ep.partial_match_indices:
                        assert comp_by_word[ep.choices[p_idx]].tags & ep.conflict_tags
                elif spec.rung == LrffcRung.LEVEL_3E:
                    assert ep.presentation == PresentationStyle.PASSAGE
                    assert len(ep.partial_match_indices) == 3
                elif spec.rung == LrffcRung.LEVEL_3F:
                    assert acc_by_word[ep.target_word].tags & ep.conflict_tags
                    for idx, cw in enumerate(ep.choices):
                        if idx != ep.target_index:
                            assert acc_by_word[cw].tags.isdisjoint(ep.conflict_tags)

            assert len(target_positions) >= min(array_size, 4)

        # Level 2A: both "You eat ..." and "You drink ..." present, 4 non-food/non-drink distractors.
        l2a_eps = suite.eval_rungs[LrffcRung.LEVEL_2A]
        assert {ep.cue_text for ep in l2a_eps} == {"You eat ...", "You drink ..."}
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
        for counts in cues_by_item.values():
            assert counts == {"class": 5, "function": 5, "feature": 5}

        # Level 3E: 25 topics x 4 rotating questions each.
        l3e_eps = suite.eval_rungs[LrffcRung.LEVEL_3E]
        qs_by_topic: dict[str, dict[str, int]] = {}
        for ep in l3e_eps:
            t_map = qs_by_topic.setdefault(ep.item_id, {})
            t_map[ep.cue_id] = t_map.get(ep.cue_id, 0) + 1
        assert len(qs_by_topic) == 25
        for t_counts in qs_by_topic.values():
            assert len(t_counts) == 4
            assert all(v == 5 for v in t_counts.values())

        # Level 3F: 1,000 strictly distinct (target_word, cue_text) LRFFC responses.
        l3f_eps = suite.eval_rungs[LrffcRung.LEVEL_3F]
        assert len({(ep.target_word, ep.cue_text) for ep in l3f_eps}) == 1000


def test_all_three_format_modes_and_presentations() -> None:
    suites = build_all_lrffc_suites(seed=17, trials_per_item=5, brief_teach_count=10)

    # 1. CLEAN_ONLY: clean numbered arrays on non-book rungs; book passages on 3B/3C/3E.
    clean_suite = suites[LrffcFormatMode.CLEAN_ONLY]
    for rung in (LrffcRung.LEVEL_2A, LrffcRung.LEVEL_2B, LrffcRung.LEVEL_2C, LrffcRung.LEVEL_2D, LrffcRung.LEVEL_3A):
        for ep in clean_suite.eval_rungs[rung]:
            assert ep.presentation == PresentationStyle.CLEAN
            body = ep.prompt.split("ARRAY:\n", maxsplit=1)[1].split("\nANSWER:", maxsplit=1)[0]
            rows = body.splitlines()
            assert len(rows) == len(ep.choices)
            for idx, row in enumerate(rows):
                assert row == f"{idx + 1}. {ep.choices[idx]}"

    # 2. PROGRESSIVE_ARRAY: clean in 2A/2B, messy in 2C/2D/3A (no passages in 2C).
    prog_arr = suites[LrffcFormatMode.PROGRESSIVE_ARRAY]
    for rung in (LrffcRung.LEVEL_2A, LrffcRung.LEVEL_2B):
        assert {ep.presentation for ep in prog_arr.eval_rungs[rung]} == {PresentationStyle.CLEAN}
    for rung in (LrffcRung.LEVEL_2C, LrffcRung.LEVEL_2D, LrffcRung.LEVEL_3A):
        assert {ep.presentation for ep in prog_arr.eval_rungs[rung]} == {PresentationStyle.MESSY}

    # 3. PROGRESSIVE_WITH_BOOK: clean in 2A/2B, mix of messy + neutral book passages in 2C, book in 3B/3C/3E.
    prog_book = suites[LrffcFormatMode.PROGRESSIVE_WITH_BOOK]
    for rung in (LrffcRung.LEVEL_2A, LrffcRung.LEVEL_2B):
        assert {ep.presentation for ep in prog_book.eval_rungs[rung]} == {PresentationStyle.CLEAN}
    assert {ep.presentation for ep in prog_book.eval_rungs[LrffcRung.LEVEL_2C]} == {
        PresentationStyle.MESSY,
        PresentationStyle.PASSAGE,
    }
    for rung in (LrffcRung.LEVEL_3B, LrffcRung.LEVEL_3C, LrffcRung.LEVEL_3E):
        assert {ep.presentation for ep in prog_book.eval_rungs[rung]} == {PresentationStyle.PASSAGE}
        for ep in prog_book.eval_rungs[rung]:
            body = ep.prompt.split("PASSAGE:\n", maxsplit=1)[1].split("\nANSWER:", maxsplit=1)[0]
            assert not re.match(r"^1\.\s", body)
            for choice in ep.choices:
                assert re.search(rf"\b{re.escape(choice)}\b", body)


def test_lrffc_strict_zero_leakage_disjointness_guard() -> None:
    for mode in LrffcFormatMode:
        suite = build_lrffc_suite(seed=13, trials_per_item=5, brief_teach_count=10, format_mode=mode)
        assert_lrffc_disjoint(suite)

    suite = build_lrffc_suite(seed=13, trials_per_item=5, brief_teach_count=10)
    # Negative test 1: teaching item leaked into Level 2D
    leaked_ep = replace(suite.eval_rungs[LrffcRung.LEVEL_2D][0], item_id=suite.teach_items[0].item_id)
    leaked_rungs = dict(suite.eval_rungs)
    leaked_rungs[LrffcRung.LEVEL_2D] = (leaked_ep, *suite.eval_rungs[LrffcRung.LEVEL_2D][1:])
    with pytest.raises(AssertionError, match="leaked into LRFFC level_2d"):
        assert_lrffc_disjoint(replace(suite, eval_rungs=leaked_rungs))

    # Negative test 2: teaching accumulated item leaked into Level 3F
    leaked_3f = replace(
        suite.eval_rungs[LrffcRung.LEVEL_3F][0],
        item_id=f"{suite.teach_accumulated_items[0].item_id}__c0",
    )
    leaked_rungs_3f = dict(suite.eval_rungs)
    leaked_rungs_3f[LrffcRung.LEVEL_3F] = (leaked_3f, *suite.eval_rungs[LrffcRung.LEVEL_3F][1:])
    with pytest.raises(AssertionError, match="leaked into LRFFC level_3f"):
        assert_lrffc_disjoint(replace(suite, eval_rungs=leaked_rungs_3f))


def test_lrffc_mastery_scoring_oracle_random_food_drink_class_and_lures() -> None:
    suites = build_all_lrffc_suites(seed=99, trials_per_item=5, brief_teach_count=10)

    # Oracle passes 9/9 rungs across all three format modes.
    for mode, suite in suites.items():
        oracle_report = evaluate_lrffc(LrffcOracleAgent(), suite, agent_name="oracle")
        assert oracle_report.format_mode == mode
        assert oracle_report.passed_rungs == 9
        assert oracle_report.highest_rung_passed == LrffcRung.LEVEL_3F
        assert oracle_report.overall_trial_accuracy == pytest.approx(1.0)
        for r in oracle_report.rungs:
            assert r.passed
            assert r.mastered_items == r.target_items

    default_suite = suites[LrffcFormatMode.PROGRESSIVE_WITH_BOOK]

    random_report = evaluate_lrffc(LrffcRandomAgent(seed=123), default_suite, agent_name="random")
    assert random_report.passed_rungs == 0
    assert random_report.highest_rung_passed is None
    assert random_report.overall_trial_accuracy < 0.20

    fd_report = evaluate_lrffc(FoodDrinkOnlyAgent(seed=456), default_suite, agent_name="food_drink_only")
    fd_by_rung = {r.rung: r for r in fd_report.rungs}
    assert fd_by_rung[LrffcRung.LEVEL_2A].passed
    for higher in (LrffcRung.LEVEL_2B, LrffcRung.LEVEL_2C, LrffcRung.LEVEL_2D, LrffcRung.LEVEL_3A):
        assert not fd_by_rung[higher].passed

    cls_report = evaluate_lrffc(ClassOnlyAgent(seed=789), default_suite, agent_name="class_only")
    cls_by_rung = {r.rung: r for r in cls_report.rungs}
    assert cls_by_rung[LrffcRung.LEVEL_2D].accuracy_by_ffc[FfcType.CLASS] == pytest.approx(1.0)
    assert not cls_by_rung[LrffcRung.LEVEL_2D].passed
    assert not cls_by_rung[LrffcRung.LEVEL_3E].passed

    # PartialLureTrapAgent exposes 100% similar_error_rate on 3A and 100% partial_match_error_rate on 3B/3C/3E.
    lure_report = evaluate_lrffc(PartialLureTrapAgent(), default_suite, agent_name="lure_trap")
    lure_by_rung = {r.rung: r for r in lure_report.rungs}
    assert not lure_by_rung[LrffcRung.LEVEL_3A].passed
    assert lure_by_rung[LrffcRung.LEVEL_3A].similar_error_rate == pytest.approx(1.0)
    for comp_rung in (LrffcRung.LEVEL_3B, LrffcRung.LEVEL_3C, LrffcRung.LEVEL_3E):
        assert not lure_by_rung[comp_rung].passed
        assert lure_by_rung[comp_rung].partial_match_error_rate == pytest.approx(1.0)

    summary = format_lrffc_report(evaluate_lrffc(LrffcOracleAgent(), default_suite, agent_name="oracle"))
    assert "LRFFC Report — oracle [progressive_with_book]" in summary
    assert "level_2a" in summary
    assert "level_3f" in summary
