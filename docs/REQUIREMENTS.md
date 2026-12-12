# Requirements

## Mission
`entailment-lab` benchmarks minimal, from-scratch Small Language Models (SLMs, targeting ~2M parameters on consumer GPUs) on high-end VB-MAPP verbal targets and relational entailment.

## Scientific Purity Invariants
1. **Zero external pretrained weights** when evaluating from-scratch contenders.
2. **Strict train/eval separation** between brief task-teaching sets and generalized evaluation items.
3. **Model-agnostic plain-text benchmark** so different tokenizers (BPE, word/concept, char-to-concept) and architectures compete on identical episodes.
4. **Always-shuffled choice arrays** so no model can exploit fixed option positions.

---

## Category 1: VP-MTS (Matching-to-Sample)

After base word-prediction training on plain text, a model is briefly taught the matching task (Identical and Non-Identical) on a small teaching subset and then evaluated across 6 progressive VB-MAPP VP-MTS rungs:

| Rung | Items to Master | Match Type | Array Size | Array Style | Distractor Difficulty |
| --- | ---: | --- | ---: | --- | --- |
| **Level 1** | 10 | Identical | 3 | Clean (shuffled rows) | Unrelated + identical-priority trap |
| **Level 2A** | 25 | Identical | 6 | Messy (no row order) | Unrelated + identical-priority trap |
| **Level 2B** | 10 | Non-Identical | 5 | Clean (shuffled rows) | Unrelated |
| **Level 2C** | 25 | Non-Identical | 10 | Messy (no row order) | Unrelated |
| **Level 2D** | 25 | Non-Identical | 10 | Messy (no row order) | 1 semantically similar distractor |
| **Level 3** | 25 | Generalized Non-Identical | 10 | Messy (no row order) | 3 semantically similar distractors |

### Specific Rules
- **Always shuffled:** Choices are randomized on every trial in both clean and messy arrays.
- **Clean vs. Messy arrays:** Clean arrays present choices in neat uniform rows. Messy arrays remove consistent row/positional structure using irregular spacing, varied separators, and unstructured placement.
- **Identical-priority rule:** On Identical rungs (`Level 1`, `Level 2A`), the item's non-identical associate (e.g., `cut` for `scissors`) may appear as a distractor alongside the identical word (`scissors`). When the identical word is present under Identical Matching, the model must choose the identical word.
- **Similar distractors:** Semantically close domain neighbors (e.g., for `scissors -> cut`, similar distractors include `glue`, `tape`, `fold`).
- **Generalized Non-Identical (`Level 3`):** Evaluated strictly on items disjoint from the brief Non-Identical teaching split (`assert_vpmts_disjoint`).
- **Mastery scoring:** An item counts as mastered when the model achieves >= 80% accuracy across repeated randomized trials of that item. A rung passes when `mastered_items >= target_items`.
