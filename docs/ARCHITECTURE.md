# Architecture

## Overview
`entailment-lab` separates benchmark definitions, episode generation, and mastery scoring from model architectures and tokenizers so any SLM contender can be plugged in via clean plain-text protocols.

```
entailment_lab/
  models/
    ollama_reference.py # Local Ollama chat client and pretrained reference adapter for all six protocols
  eval/
    runner.py          # Suite selection, quick trials, whole-item caps and unified scoring reports
    __main__.py        # python -m entailment_lab.eval CLI
  vpmts/
    items.py           # Concept bank (60 items across 6 domains) + word-prediction corpus
    benchmark.py       # 6-rung VP-MTS matching builder, clean/messy formatter, disjointness guard
    scorer.py          # Model-agnostic VpmtsAgent protocol, mastery scorer, reference test agents
    sorting.py         # VP-MTS Level 3A (5x5), 3B (8x5), 3C (10x8) unmodeled category sorting
  lrffc/
    items.py           # Level 2 concept bank (64 items across 8 domains incl. food/drink) + corpus
    level3.py          # Level 3 banks (30 compound items, 28 topics, 112 accumulated items -> 1000+ cues)
    benchmark.py       # 9-rung LRFFC (2A-2D & 3A-3F) builder, 3 format modes, disjointness guard
    scorer.py          # Model-agnostic LrffcAgent protocol, FFC/lure scorer, reference agents
  intraverbal/
    items.py           # Non-personal Level 2A-2D banks + Level 3A 366-item accumulated bank
    passages.py        # Level 3B passages (15+ words), 3C events (8+ words), 3D rotating topics
    benchmark.py       # 8-rung Intraverbal (2A-3D) builder, word-prediction corpus, disjointness guard
    scorer.py          # Generative IntraverbalAgent protocol, semantic/length scorer, reference agents
  reading/
    items.py           # 26-letter alphabet bank (spoken names <-> uppercase/lowercase glyphs) + corpus
    benchmark.py       # Reading Level 3A (uppercase) & 3B (lowercase) letter LD builder + guard
    scorer.py          # Model-agnostic ReadingAgent protocol, mastery scorer, reference agents
  entailment/
    relations.py       # 5 real-word RFT frames (Coord, Comp, Opp, Hier, Temp) across 54 chains
    benchmark.py       # 6-rung Mutual & Combinatorial Entailment (L1-L3 expanding repertoires) + guard
    scorer.py          # Model-agnostic EntailmentAgent protocol, frame/hop/trap scorer, reference agents
tests/
  test_vpmts.py        # VP-MTS matching structural, purity, disjointness, and scoring tests
  test_vpmts_sorting.py# VP-MTS Level 3A/3B/3C unmodeled sorting tests
  test_lrffc.py        # LRFFC 9-rung (2A-3F) structural, unambiguity, 3-mode, lure, and scoring tests
  test_intraverbal.py  # Intraverbal 8-rung (2A-3D) non-personal, passage, description, and scoring tests
  test_reading.py      # Reading Level 3A & 3B uppercase/lowercase LD and disjointness tests
  test_entailment.py   # Mutual & Combinatorial Entailment L1-L3 repertoire, zero-leakage, trap & scoring tests
```

## Running the benchmarks

`python -m entailment_lab.eval --agent oracle` runs the complete harness. Use
`--agent random` for a seeded chance control. Its intraverbal responses are drawn
from the teaching split. Select protocols with e.g. `--suites vpmts_sorting,reading`.

To record a local Ollama smoke run, start the server and run the following command.

```sh
python -m entailment_lab.eval --agent ollama:qwen2.5-coder:7b --quick --max-items-per-rung 25 --output reports/qwen2.5-coder-7b-quick.json
```

Ollama scores are pretrained reference ceilings. The JSON and Markdown identify
them with `is_pretrained_reference`. Entailment prompts retrieve facts from the
training premises using the visible sample word. `--no-premises` omits these
facts and the relation legend.

`--quick` uses one repetition per cue, edge, letter or sorting rung. The optional
cap takes distinct items in seeded suite order and keeps all their cues and
repetitions. Sorting takes complete trials. Each rung records the number of
trials run and available in that configuration. Capped results retain the
full item targets for matching, LRFFC, intraverbal and reading. Entailment
uses the number of distinct edges evaluated, and sorting uses the rung's
category count. Each suite report records both the per-item `mastery_threshold`
and the `rung_mastery_threshold` (0.80). For example, eight of ten mastered
letters pass a reading rung.
The pooled accuracy counts one unit per choice or generated response and one
per sorted word. `parse_failures` counts choices defaulted to index zero and
`sort_repairs` counts trials whose partition needed repair.

## Quality Control

- CI is delegated to `Renso0905/ai-factory/.github/workflows/project-ci.yml@v1` via `.github/workflows/ci.yml`.
- With `pyproject.toml` present, `factory / quality` automatically runs Node checks plus Python `ruff check .` and `pytest`.
- `factory / policy` validates repository standards and security rules directly from `ai-factory@v1`.
