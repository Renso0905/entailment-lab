"""Run the existing benchmark builders and scorers through a common reporting interface."""

import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from time import perf_counter

from entailment_lab import entailment, intraverbal, lrffc, reading, vpmts
from entailment_lab.models.ollama_reference import DEFAULT_URL, OllamaClient, OllamaReferenceAgent


class RandomIntraverbalAgent:
    """Seeded chance control drawing responses exclusively from the teaching split."""

    def __init__(self, seed, teaching):
        self.rng = random.Random(seed)
        self.answers = tuple(ep.reference_answer for ep in teaching)

    def respond(self, episode):
        return self.rng.choice(self.answers)


@dataclass(frozen=True)
class Benchmark:
    build: Callable
    evaluate: Callable
    oracle_agent: Callable
    random_agent: Callable | None
    quick_parameter: str | None


BENCHMARKS = {
    "vpmts": Benchmark(
        vpmts.build_vpmts_suite, vpmts.evaluate_vpmts, vpmts.OracleAgent, vpmts.RandomAgent, "trials_per_item"
    ),
    "vpmts_sorting": Benchmark(
        vpmts.build_vpmts_sorting_suite,
        vpmts.evaluate_vpmts_sorting,
        vpmts.OracleSortAgent,
        vpmts.RandomSortAgent,
        "num_trials",
    ),
    "lrffc": Benchmark(
        lrffc.build_lrffc_suite, lrffc.evaluate_lrffc, lrffc.LrffcOracleAgent, lrffc.LrffcRandomAgent, "trials_per_item"
    ),
    "intraverbal": Benchmark(
        intraverbal.build_intraverbal_suite,
        intraverbal.evaluate_intraverbal,
        intraverbal.IntraverbalOracleAgent,
        None,
        None,
    ),
    "reading": Benchmark(
        reading.build_reading_suite,
        reading.evaluate_reading,
        reading.ReadingOracleAgent,
        reading.ReadingRandomAgent,
        "trials_per_letter",
    ),
    "entailment": Benchmark(
        entailment.build_entailment_suite,
        entailment.evaluate_entailment,
        entailment.EntailmentOracleAgent,
        entailment.EntailmentRandomAgent,
        "trials_per_edge",
    ),
}


def _cap_items(suite, limit):
    if limit is None:
        return suite
    rungs = {}
    for rung, episodes in suite.eval_rungs.items():
        if isinstance(suite, vpmts.VpmtsSortSuite):
            rungs[rung] = episodes[:limit]
        else:
            item_ids = list(dict.fromkeys(ep.item_id for ep in episodes))
            selected = set(item_ids[:limit])
            rungs[rung] = tuple(ep for ep in episodes if ep.item_id in selected)
    return replace(suite, eval_rungs=rungs)


def run_evaluation(
    agent: str,
    suites: Sequence[str] = tuple(BENCHMARKS),
    *,
    seed: int = 42,
    quick: bool = False,
    max_items_per_rung: int | None = None,
    ollama_url: str = DEFAULT_URL,
    timeout: float = 120.0,
    include_premises: bool = True,
    transport: Callable | None = None,
) -> dict:
    """Return JSON-ready scorer reports plus accuracy pooled over the scored units."""
    if not suites or len(set(suites)) != len(suites) or any(name not in BENCHMARKS for name in suites):
        raise ValueError("Select distinct suites from " + ", ".join(BENCHMARKS))
    if max_items_per_rung is not None and max_items_per_rung < 1:
        raise ValueError("max-items-per-rung must be positive")
    client = None
    if agent.startswith("ollama:") and (model := agent.removeprefix("ollama:").strip()):
        options = {"transport": transport} if transport is not None else {}
        client = OllamaClient(model, ollama_url, timeout, **options)
    elif agent not in ("oracle", "random"):
        raise ValueError("Choose random, oracle, or ollama:<model>")

    started = perf_counter()
    suite_reports = {}
    total_correct = total_units = 0
    for name in suites:
        suite_start = perf_counter()
        benchmark = BENCHMARKS[name]
        kwargs = {benchmark.quick_parameter: 1} if quick and benchmark.quick_parameter else {}
        full_suite = benchmark.build(seed=seed, **kwargs)
        suite = _cap_items(full_suite, max_items_per_rung)
        if client:
            premises = suite.train_premises if name == "entailment" else ()
            adapter = OllamaReferenceAgent(client, train_premises=premises, include_premises=include_premises)
        elif agent == "oracle":
            adapter = benchmark.oracle_agent()
        elif benchmark.random_agent:
            adapter = benchmark.random_agent(seed)
        else:
            adapter = RandomIntraverbalAgent(seed, suite.teach_episodes)

        result = asdict(benchmark.evaluate(adapter, suite, agent_name=agent))
        sorting = name == "vpmts_sorting"
        for rung in result["rungs"]:
            key = rung["rung"]
            episodes = suite.eval_rungs[key]
            rung["trials"] = len(episodes)
            rung["available_trials"] = len(full_suite.eval_rungs[key])
            units = sum(len(ep.shuffled_words) for ep in episodes) if sorting else len(episodes)
            accuracy = rung["overall_item_accuracy"] if sorting else rung["trial_accuracy"]
            total_correct += round(accuracy * units)
            total_units += units
        result.update(
            is_pretrained_reference=client is not None,
            elapsed_seconds=perf_counter() - suite_start,
            parse_failures=getattr(adapter, "parse_failures", 0),
            sort_repairs=getattr(adapter, "sort_repairs", 0),
        )
        suite_reports[name] = result
    return {
        "agent": agent,
        "is_pretrained_reference": client is not None,
        "seed": seed,
        "quick": quick,
        "max_items_per_rung": max_items_per_rung,
        "include_premises": include_premises if client else None,
        "scored_units": total_units,
        "correct_units": total_correct,
        "overall_accuracy": total_correct / total_units,
        "elapsed_seconds": perf_counter() - started,
        "parse_failures": sum(s["parse_failures"] for s in suite_reports.values()),
        "sort_repairs": sum(s["sort_repairs"] for s in suite_reports.values()),
        "suites": suite_reports,
    }


def format_summary(report: dict) -> str:
    lines = [
        f"**{report['agent']}** | is_pretrained_reference={report['is_pretrained_reference']} | "
        f"overall accuracy {report['overall_accuracy']:.2%} ({report['correct_units']}/{report['scored_units']}) | "
        f"{report['elapsed_seconds']:.1f}s | parse_failures={report['parse_failures']} | "
        f"sort_repairs={report['sort_repairs']}",
        "",
        "| Suite | Rung | Trials run / available | Accuracy | Scorer result |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for name, suite in report["suites"].items():
        for rung in suite["rungs"]:
            accuracy = rung.get("trial_accuracy", rung.get("overall_item_accuracy"))
            status = "PASS" if rung["passed"] else "FAIL"
            if rung["trials"] < rung["available_trials"]:
                status += " (sample)"
            lines.append(
                f"| {name} | {rung['rung']} | {rung['trials']} / {rung['available_trials']} "
                f"| {accuracy:.2%} | {status} |"
            )
    return "\n".join(lines)
