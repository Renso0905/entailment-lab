"""VB-MAPP LRFFC (Listener Responding by Function, Feature, and Class) benchmark package."""

from __future__ import annotations

from entailment_lab.lrffc.benchmark import (
    LRFFC_RUNG_SPECS,
    LrffcEpisode,
    LrffcFormatMode,
    LrffcRung,
    LrffcRungSpec,
    LrffcSuite,
    PresentationStyle,
    assert_lrffc_disjoint,
    build_all_lrffc_suites,
    build_lrffc_suite,
    format_book_passage,
    format_lrffc_choices,
)
from entailment_lab.lrffc.items import (
    LRFFC_ITEMS,
    FfcType,
    LrffcCue,
    LrffcItem,
    build_lrffc_word_prediction_corpus,
)
from entailment_lab.lrffc.scorer import (
    ClassOnlyAgent,
    FoodDrinkOnlyAgent,
    LrffcAgent,
    LrffcOracleAgent,
    LrffcRandomAgent,
    LrffcReport,
    LrffcRungReport,
    evaluate_lrffc,
    format_lrffc_report,
)

__all__ = [
    "ClassOnlyAgent",
    "FfcType",
    "FoodDrinkOnlyAgent",
    "LRFFC_ITEMS",
    "LRFFC_RUNG_SPECS",
    "LrffcAgent",
    "LrffcCue",
    "LrffcEpisode",
    "LrffcFormatMode",
    "LrffcItem",
    "LrffcOracleAgent",
    "LrffcRandomAgent",
    "LrffcReport",
    "LrffcRung",
    "LrffcRungReport",
    "LrffcRungSpec",
    "LrffcSuite",
    "PresentationStyle",
    "assert_lrffc_disjoint",
    "build_all_lrffc_suites",
    "build_lrffc_suite",
    "build_lrffc_word_prediction_corpus",
    "evaluate_lrffc",
    "format_book_passage",
    "format_lrffc_choices",
    "format_lrffc_report",
]
