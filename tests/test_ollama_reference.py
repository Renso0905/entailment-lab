"""Offline adapter tests capture the same request bodies sent to a local Ollama server."""

import io
import json
from dataclasses import replace

import pytest

from entailment_lab.entailment import build_entailment_suite
from entailment_lab.intraverbal import IntraverbalRung, build_intraverbal_suite
from entailment_lab.models.ollama_reference import OllamaClient, OllamaReferenceAgent
from entailment_lab.vpmts import VpmtsRung, build_vpmts_sorting_suite, build_vpmts_suite


def make_agent(reply, **kwargs):
    calls = []

    def transport(request, *, timeout):
        payload = json.loads(request.data)
        assert request.full_url == "http://127.0.0.1:11434/api/chat"
        assert request.get_method() == "POST"
        assert request.get_header("Content-type") == "application/json"
        assert payload["stream"] is False
        assert payload["options"]["temperature"] == 0
        assert payload["model"] == "mock:7b"
        assert timeout == 7
        calls.append(payload["messages"][0]["content"])
        return io.BytesIO(json.dumps({"message": {"content": reply}}).encode())

    return OllamaReferenceAgent(OllamaClient("mock:7b", timeout=7, transport=transport), **kwargs), calls


@pytest.fixture(scope="module")
def matching():
    return build_vpmts_suite(trials_per_item=1)


@pytest.mark.parametrize(
    ("reply", "expected", "failures"),
    [
        ("2", 1, 0),
        ('{"choice": 3}', 2, 0),
        (" PEAR ", 1, 0),
        ("I choose peach.", 2, 0),
        ("pear or peach", 0, 1),
        ("appears", 0, 1),
        ("9", 0, 1),
        ('{"choice": true}', 0, 1),
    ],
)
def test_choice_parsing_and_prompt(matching, reply, expected, failures):
    agent, calls = make_agent(reply)
    episode = replace(matching.eval_rungs[VpmtsRung.LEVEL_1][0], choices=("apple", "pear", "peach"))
    assert agent.select_choice(episode) == expected
    assert agent.parse_failures == failures
    assert episode.prompt in calls[0]
    assert "1. apple\n2. pear\n3. peach" in calls[0]
    assert "identical word" in calls[0]


def test_entailment_context_uses_only_training():
    suite = build_entailment_suite(trials_per_edge=1)
    episode = next(iter(suite.eval_rungs.values()))[0]
    # Corrupt private scorer metadata. Model input must depend only on the public task and training split.
    changed = replace(episode, target_word="SECRET_TARGET", chain_id="SECRET_CHAIN", target_index=999)
    agent, calls = make_agent("2", train_premises=suite.train_premises)
    agent.select_choice(episode)
    agent.select_choice(changed)
    assert calls[0] == calls[1]
    assert "SECRET" not in calls[1]
    assert "Relation symbols" in calls[0]
    assert any(edge.to_sentence() in calls[0] for edge in suite.train_premises if edge.chain_id == episode.chain_id)
    disabled, plain = make_agent("2", train_premises=suite.train_premises, include_premises=False)
    disabled.select_choice(episode)
    assert plain[0].startswith(episode.prompt)
    assert "Relation symbols" not in plain[0]


@pytest.fixture(scope="module")
def sorting():
    return next(iter(build_vpmts_sorting_suite(num_trials=1).eval_rungs.values()))[0]


@pytest.mark.parametrize("damage", ["none", "duplicate", "missing", "unknown", "extra", "malformed"])
def test_sorting_preserves_or_repairs_partition(sorting, damage):
    words, size = sorting.shuffled_words, sorting.items_per_category
    piles = [list(words[i : i + size]) for i in range(0, len(words), size)]
    if damage == "duplicate":
        piles[0][1] = piles[0][0]
    elif damage == "missing":
        piles.pop()
    elif damage == "unknown":
        piles[0][1] = "absent word"
    elif damage == "extra":
        piles.append([])
    reply = "invalid json" if damage == "malformed" else json.dumps({"groups": piles})
    agent, _ = make_agent(reply)
    groups = agent.sort_items(sorting)
    assert len(groups) == len(words) // size
    assert all(len(group) == size for group in groups)
    assert sorted(word for group in groups for word in group) == sorted(words)
    if damage == "none":
        assert groups == tuple(map(tuple, piles))
    assert agent.sort_repairs == int(damage != "none")
    assert agent.sort_items(sorting) == groups


def test_response_mode_controls_prompt():
    suite = build_intraverbal_suite()
    agent, calls = make_agent("Some plain text.")
    for rung in (IntraverbalRung.LEVEL_2A, IntraverbalRung.LEVEL_3C):
        ep = replace(suite.eval_rungs[rung][0], reference_answer="SECRET")
        assert agent.respond(ep) == "Some plain text."
        assert ep.prompt in calls[-1] and "SECRET" not in calls[-1]
    assert "1-5 words" in calls[0]
    assert "10-25 words" in calls[1] and "1-2 plain sentences" in calls[1]
