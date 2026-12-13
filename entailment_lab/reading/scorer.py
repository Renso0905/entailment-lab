"""Model-agnostic VB-MAPP Reading Level 3A/3B mastery scorer and reference test agents."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Protocol

from entailment_lab.mastery import RUNG_MASTERY_THRESHOLD, passes_rung
from entailment_lab.reading.benchmark import (
    READING_RUNG_SPECS,
    ReadingEpisode,
    ReadingRung,
    ReadingSuite,
)


class ReadingAgent(Protocol):
    """Minimal model-agnostic interface any SLM implements for Reading letter LD scoring."""

    def select_choice(self, episode: ReadingEpisode) -> int:
        """Return the chosen 0-based index into `episode.choices`."""


@dataclass(frozen=True)
class ReadingRungReport:
    """Mastery summary for a single Reading rung (Level 3A or Level 3B)."""

    rung: ReadingRung
    label: str
    target_letters: int
    evaluated_letters: int
    mastered_letters: int
    passed: bool
    trial_accuracy: float
    letter_mastery_rate: float


@dataclass(frozen=True)
class ReadingReport:
    """Complete VB-MAPP Reading Level 3A/3B evaluation report."""

    agent_name: str
    mastery_threshold: float
    passed_rungs: int
    total_rungs: int
    highest_rung_passed: ReadingRung | None
    overall_trial_accuracy: float
    rungs: tuple[ReadingRungReport, ...]
    rung_mastery_threshold: float = RUNG_MASTERY_THRESHOLD


def evaluate_reading(
    agent: ReadingAgent,
    suite: ReadingSuite,
    agent_name: str = "unnamed_agent",
    mastery_threshold: float = 0.80,
) -> ReadingReport:
    """Evaluate any model-agnostic `ReadingAgent` across Level 3A and Level 3B."""
    if not (0.0 < mastery_threshold <= 1.0):
        raise ValueError("mastery_threshold must be in (0.0, 1.0]")

    rung_reports: list[ReadingRungReport] = []
    total_correct = 0
    total_trials = 0
    highest_passed: ReadingRung | None = None

    for spec in READING_RUNG_SPECS:
        episodes = suite.eval_rungs[spec.rung]
        per_letter_hits: dict[str, list[int]] = {}
        rung_correct = 0

        for ep in episodes:
            pred = int(agent.select_choice(ep))
            if not (0 <= pred < len(ep.choices)):
                raise ValueError(f"Agent returned out-of-range choice index {pred} for array size {len(ep.choices)}")
            correct = int(pred == ep.target_index)
            per_letter_hits.setdefault(ep.item_id, []).append(correct)
            rung_correct += correct
            total_correct += correct
            total_trials += 1

        evaluated = len(per_letter_hits)
        mastered = sum(1 for hits in per_letter_hits.values() if (sum(hits) / len(hits)) >= mastery_threshold)
        passed = passes_rung(mastered, spec.target_letters)
        if passed:
            highest_passed = spec.rung

        trial_acc = rung_correct / len(episodes) if episodes else 0.0
        rate = mastered / evaluated if evaluated else 0.0
        rung_reports.append(
            ReadingRungReport(
                rung=spec.rung,
                label=spec.label,
                target_letters=spec.target_letters,
                evaluated_letters=evaluated,
                mastered_letters=mastered,
                passed=passed,
                trial_accuracy=trial_acc,
                letter_mastery_rate=rate,
            )
        )

    passed_rungs = sum(1 for r in rung_reports if r.passed)
    overall_acc = total_correct / total_trials if total_trials else 0.0
    return ReadingReport(
        agent_name=agent_name,
        mastery_threshold=mastery_threshold,
        passed_rungs=passed_rungs,
        total_rungs=len(rung_reports),
        highest_rung_passed=highest_passed,
        overall_trial_accuracy=overall_acc,
        rungs=tuple(rung_reports),
    )


def format_reading_report(report: ReadingReport) -> str:
    """Format a compact tabular summary of a Reading Level 3A/3B evaluation."""
    lines = [
        f"Reading Report — {report.agent_name} "
        f"(Passed {report.passed_rungs}/{report.total_rungs} rungs | Overall Trial Acc: "
        f"{report.overall_trial_accuracy * 100:.1f}%)",
        f"{'Rung':<10} {'Mastered':>10} {'Status':>8} {'TrialAcc':>9}",
    ]
    for r in report.rungs:
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"{r.rung.value:<10} {r.mastered_letters:>4}/{r.target_letters:<5} "
            f"{status:>8} {r.trial_accuracy * 100:8.1f}%"
        )
    return "\n".join(lines)


class ReadingOracleAgent:
    """Reference upper-bound agent for Reading harness verification."""

    def select_choice(self, episode: ReadingEpisode) -> int:
        return episode.target_index


class ReadingRandomAgent:
    """Deterministic chance-level baseline for Reading harness verification."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_choice(self, episode: ReadingEpisode) -> int:
        return self._rng.randrange(len(episode.choices))


class UppercaseOnlyAgent:
    """Diagnostic agent that knows uppercase letters (passes 3A) but guesses on lowercase (fails 3B)."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_choice(self, episode: ReadingEpisode) -> int:
        if episode.letter_case == "uppercase":
            return episode.target_index
        return self._rng.randrange(len(episode.choices))
