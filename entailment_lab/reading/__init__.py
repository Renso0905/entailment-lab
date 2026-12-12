"""VB-MAPP Level 3 Reading (uppercase and lowercase letter LD) benchmark package."""

from __future__ import annotations

from entailment_lab.reading.benchmark import (
    READING_RUNG_SPECS,
    ReadingEpisode,
    ReadingRung,
    ReadingRungSpec,
    ReadingSuite,
    assert_reading_disjoint,
    build_reading_suite,
)
from entailment_lab.reading.items import (
    READING_LETTERS,
    LetterItem,
    build_reading_word_prediction_corpus,
)
from entailment_lab.reading.scorer import (
    ReadingAgent,
    ReadingOracleAgent,
    ReadingRandomAgent,
    ReadingReport,
    ReadingRungReport,
    UppercaseOnlyAgent,
    evaluate_reading,
    format_reading_report,
)

__all__ = [
    "LetterItem",
    "READING_LETTERS",
    "READING_RUNG_SPECS",
    "ReadingAgent",
    "ReadingEpisode",
    "ReadingOracleAgent",
    "ReadingRandomAgent",
    "ReadingReport",
    "ReadingRung",
    "ReadingRungReport",
    "ReadingRungSpec",
    "ReadingSuite",
    "UppercaseOnlyAgent",
    "assert_reading_disjoint",
    "build_reading_suite",
    "build_reading_word_prediction_corpus",
    "evaluate_reading",
    "format_reading_report",
]
