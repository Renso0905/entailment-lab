"""Model-agnostic VB-MAPP Intraverbal (Levels 2A-3D) generative scorer and reference agents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from entailment_lab.intraverbal.benchmark import (
    INTRAVERBAL_RUNG_SPECS,
    IntraverbalEpisode,
    IntraverbalRung,
    IntraverbalSuite,
)
from entailment_lab.mastery import RUNG_MASTERY_THRESHOLD, passes_rung

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


class IntraverbalAgent(Protocol):
    """Minimal model-agnostic generative interface any SLM implements for Intraverbal scoring."""

    def respond(self, episode: IntraverbalEpisode) -> str:
        """Return a plain-text verbal response to `episode.prompt`."""


@dataclass(frozen=True)
class IntraverbalRungReport:
    """Mastery summary for a single Intraverbal rung."""

    rung: IntraverbalRung
    label: str
    target_items: int
    evaluated_items: int
    mastered_items: int
    passed: bool
    trial_accuracy: float
    item_mastery_rate: float
    avg_response_words: float


@dataclass(frozen=True)
class IntraverbalReport:
    """Complete 8-rung VB-MAPP Intraverbal (Levels 2A-3D) evaluation report."""

    agent_name: str
    mastery_threshold: float
    passed_rungs: int
    total_rungs: int
    highest_rung_passed: IntraverbalRung | None
    overall_trial_accuracy: float
    rungs: tuple[IntraverbalRungReport, ...]
    rung_mastery_threshold: float = RUNG_MASTERY_THRESHOLD


def _normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def score_intraverbal_response(episode: IntraverbalEpisode, response: str) -> bool:
    """Verify whether a plain-text generative response satisfies the episode's mastery criteria."""
    norm = _normalize_text(response)
    words = norm.split()
    if not words:
        return False

    if episode.response_mode == "description":
        # Level 3C: require >= min_words (8+), anti-spam lexical diversity (>= 6 unique words),
        # and semantic fidelity across >= min_concept_groups event concept groups.
        if len(words) < episode.min_words:
            return False
        if len(set(words)) < min(6, episode.min_words):
            return False
        matched_groups = 0
        for group in episode.required_concept_groups:
            if any(re.search(rf"\b{re.escape(_normalize_text(term))}\b", norm) for term in group):
                matched_groups += 1
        return matched_groups >= episode.min_concept_groups

    # Short-answer intraverbal (2A, 2B, 2C, 2D, 3A, 3B, 3D):
    # Prevent vocabulary-dumping spam (cap at 20 words) while allowing concise full-sentence answers.
    if len(words) > 20:
        return False
    return any(
        re.search(rf"\b{re.escape(_normalize_text(ans))}\b", norm) is not None for ans in episode.acceptable_answers
    )


def evaluate_intraverbal(
    agent: IntraverbalAgent,
    suite: IntraverbalSuite,
    agent_name: str = "unnamed_agent",
    mastery_threshold: float = 0.80,
) -> IntraverbalReport:
    """Evaluate any generative `IntraverbalAgent` across all 8 VB-MAPP Intraverbal rungs."""
    if not (0.0 < mastery_threshold <= 1.0):
        raise ValueError("mastery_threshold must be in (0.0, 1.0]")

    rung_reports: list[IntraverbalRungReport] = []
    total_correct = 0
    total_trials = 0
    highest_passed: IntraverbalRung | None = None

    for spec in INTRAVERBAL_RUNG_SPECS:
        episodes = suite.eval_rungs[spec.rung]
        per_item_cues: dict[str, dict[str, list[int]]] = {}
        rung_correct = 0
        total_words = 0

        for ep in episodes:
            resp = str(agent.respond(ep))
            total_words += len(_normalize_text(resp).split())
            correct = int(score_intraverbal_response(ep, resp))
            per_item_cues.setdefault(ep.item_id, {}).setdefault(ep.cue_id, []).append(correct)
            rung_correct += correct
            total_correct += correct
            total_trials += 1

        evaluated = len(per_item_cues)
        mastered = sum(
            1
            for cue_map in per_item_cues.values()
            if len(cue_map) >= spec.cues_per_item
            and all((sum(hits) / len(hits)) >= mastery_threshold for hits in cue_map.values())
        )
        passed = passes_rung(mastered, spec.target_items)
        if passed:
            highest_passed = spec.rung

        trial_acc = rung_correct / len(episodes) if episodes else 0.0
        item_rate = mastered / evaluated if evaluated else 0.0
        avg_words = total_words / len(episodes) if episodes else 0.0

        rung_reports.append(
            IntraverbalRungReport(
                rung=spec.rung,
                label=spec.label,
                target_items=spec.target_items,
                evaluated_items=evaluated,
                mastered_items=mastered,
                passed=passed,
                trial_accuracy=trial_acc,
                item_mastery_rate=item_rate,
                avg_response_words=avg_words,
            )
        )

    passed_rungs = sum(1 for r in rung_reports if r.passed)
    overall_acc = total_correct / total_trials if total_trials else 0.0
    return IntraverbalReport(
        agent_name=agent_name,
        mastery_threshold=mastery_threshold,
        passed_rungs=passed_rungs,
        total_rungs=len(rung_reports),
        highest_rung_passed=highest_passed,
        overall_trial_accuracy=overall_acc,
        rungs=tuple(rung_reports),
    )


def format_intraverbal_report(report: IntraverbalReport) -> str:
    """Format a compact tabular summary of an Intraverbal evaluation run."""
    lines = [
        f"Intraverbal Report — {report.agent_name} "
        f"(Passed {report.passed_rungs}/{report.total_rungs} rungs | Overall Trial Acc: "
        f"{report.overall_trial_accuracy * 100:.1f}%)",
        f"{'Rung':<10} {'Mastered':>10} {'Status':>8} {'TrialAcc':>9} {'AvgWords':>9}",
    ]
    for r in report.rungs:
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"{r.rung.value:<10} {r.mastered_items:>4}/{r.target_items:<5} {status:>8} "
            f"{r.trial_accuracy * 100:8.1f}% {r.avg_response_words:8.1f}"
        )
    return "\n".join(lines)


class IntraverbalOracleAgent:
    """Reference upper-bound generative agent (returns canonical reference answer)."""

    def respond(self, episode: IntraverbalEpisode) -> str:
        return episode.reference_answer


class IntraverbalEmptyAgent:
    """Zero-knowledge baseline returning empty strings."""

    def respond(self, episode: IntraverbalEpisode) -> str:
        return ""


class FillInOnlyAgent:
    """Diagnostic agent that completes Level 2A/2B fill-ins accurately but cannot answer WH/passage/event cues."""

    def respond(self, episode: IntraverbalEpisode) -> str:
        if episode.rung in (IntraverbalRung.LEVEL_2A, IntraverbalRung.LEVEL_2B):
            return episode.reference_answer
        return "unknown"


class ShortDescriptionAgent:
    """Diagnostic agent that returns < 8-word event summaries (exposes Level 3C 8+ word requirement)."""

    def respond(self, episode: IntraverbalEpisode) -> str:
        if episode.rung == IntraverbalRung.LEVEL_3C:
            # Only 4 words — fails the >= 8-word requirement even if keywords match.
            return " ".join(episode.reference_answer.split()[:4])
        return episode.reference_answer
