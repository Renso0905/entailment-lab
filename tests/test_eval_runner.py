"""Integration tests for the public CLI and the six protocol runners."""

import io
import json
import subprocess
import sys

import pytest

from entailment_lab.eval.runner import BENCHMARKS, format_summary, run_evaluation


def test_oracle_full_runner():
    report = run_evaluation("oracle")
    assert report["overall_accuracy"] == 1
    assert report["is_pretrained_reference"] is False
    assert tuple(report["suites"]) == tuple(BENCHMARKS)
    assert sum(s["total_rungs"] for s in report["suites"].values()) == 34
    for suite in report["suites"].values():
        assert suite["passed_rungs"] == suite["total_rungs"]
        assert suite["is_pretrained_reference"] is False


def test_random_quick_cap_keeps_sibling_cues_and_weights_sort_words():
    kwargs = dict(quick=True, seed=9, max_items_per_rung=1)
    report = run_evaluation("random", **kwargs)
    repeat = run_evaluation("random", **kwargs)
    assert 0 < report["overall_accuracy"] < 1
    assert report["overall_accuracy"] == repeat["overall_accuracy"]
    correct = units = 0
    for name, suite in report["suites"].items():
        assert suite["is_pretrained_reference"] is False
        for rung in suite["rungs"]:
            if name == "vpmts_sorting":
                n = rung["target_categories"] * rung["items_per_category"]
                correct += round(n * rung["overall_item_accuracy"])
            else:
                n = rung["trials"]
                correct += round(n * rung["trial_accuracy"])
            units += n
    assert report["scored_units"] == units
    assert report["correct_units"] == correct
    assert report["overall_accuracy"] == correct / units
    rungs = {r["rung"]: r for r in report["suites"]["lrffc"]["rungs"]}
    assert rungs["level_2d"]["trials"] == 3
    assert rungs["level_3e"]["trials"] == 4
    assert rungs["level_3f"]["available_trials"] == 1000


def test_mock_ollama_all_protocols():
    calls = []

    def transport(request, *, timeout):
        assert request.full_url == "http://example.invalid/api/chat"
        calls.append(json.loads(request.data)["model"])
        return io.BytesIO(b'{"message":{"content":"???"}}')

    result = run_evaluation(
        "ollama:mock:7b",
        quick=True,
        max_items_per_rung=1,
        ollama_url="http://example.invalid/",
        transport=transport,
    )
    assert result["is_pretrained_reference"] is True
    expected_failures = 0
    expected_calls = 0
    for name, report in result["suites"].items():
        assert report["is_pretrained_reference"] is True
        trials = sum(r["trials"] for r in report["rungs"])
        if name not in ("intraverbal", "vpmts_sorting"):
            expected_failures += trials
        expected_calls += trials
    assert calls == ["mock:7b"] * expected_calls
    assert result["parse_failures"] == expected_failures
    assert result["sort_repairs"] == 3
    summary = format_summary(result)
    assert "is_pretrained_reference=True" in summary
    assert "parse_failures=" in summary and "sort_repairs=3" in summary


def test_module_cli_writes_json_and_prints_markdown(tmp_path):
    output = tmp_path / "reports" / "oracle.json"
    invocation = subprocess.run(
        [
            sys.executable,
            "-m",
            "entailment_lab.eval",
            "--agent",
            "oracle",
            "--quick",
            "--suites",
            "reading,entailment",
            "--seed",
            "8",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["seed"] == 8 and report["quick"]
    assert list(report["suites"]) == ["reading", "entailment"]
    assert "is_pretrained_reference=False" in invocation.stdout
    assert "| reading | level_3a | 10 / 10 | 100.00% | PASS |" in invocation.stdout


@pytest.mark.parametrize(
    "kwargs",
    [
        {"agent": "ollama:"},
        {"agent": "other"},
        {"agent": "oracle", "max_items_per_rung": 0},
        {"agent": "oracle", "suites": ("reading", "typo")},
        {"agent": "oracle", "suites": ()},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        run_evaluation(**kwargs)
