# VisFactory — a code-first Visual Task Factory

**Track: Visual Task Factory (Innodata AI Hackathon 2026 · New Delhi Finale)**

VisFactory generates visual reasoning tasks from explicit, machine-readable scene
specs. Every task in the dataset is produced by:

```
spec (deterministic scene definition)
   ├─→ renderer          → the image
   ├─→ answer computer   → ground-truth answer (computed, not labeled)
   └─→ distractor writer → plausible wrong choices (from the spec's parameters)
```

Because the image and the labels come from the *same* spec, every task ships
with an **independently verifiable answer** — no human labeling, no
model-generated labels, and zero labeling cost at any dataset size.

## What's here

| path | what it is |
|---|---|
| `src/visfactory/spec.py` | machine-readable task spec schema |
| `src/visfactory/families.py` | task-family generators (scene specs + question + answer) |
| `src/visfactory/render.py` | renders the spec into an image (pure Pillow, deterministic) |
| `src/visfactory/verify.py` | re-derives every answer from the rendered image pixels and diffs against the spec's answer — the verification gate |
| `src/visfactory/build.py` | builds the dataset: generate → render → verify → write manifest |
| `src/visfactory/evalharness.py` | OpenAI-compatible eval harness: blind (text-only) and vision modes |

## Dataset

`dataset/tasks.jsonl` — 144 verified tasks across 3 families × 2 difficulties
(easy/medium/hard where defined):

- **count_objects** — count shapes by color × shape in a rendered scene
- **chart_value** — read exact values off synthetic bar charts
- **spatial_grid** — reason about relative positions on a grid

`dataset/manifest.json` records per-task image SHA-256 and spec SHA-256 so the
whole set is tamper-auditable.

## Verification

`verify.py` runs a second pass that *reads the rendered image back* with
classical image processing (connected components, color filters, pixel
geometry), re-derives the answer from pixels alone, and fails the build if the
pixel-derived answer disagrees with the spec-derived answer. The shipped
dataset is 144/144 verified.

## Results (blind vs vision gap)

Same model (subq-savant-1.4), same 60-task stratified sample:

| eval | accuracy | chance |
|---|---|---|
| blind (text only, no image) | **18.3%** | 25% |
| vision (image + question) | **96.7%** | 25% |

The 78-point gap is the point: the tasks require actually looking. The blind
baseline sits below chance, so a model cannot game the set by guessing from
choice text alone — and per-family, vision reaches 100% on chart_value and
count_objects, 90% on spatial_grid.

Reproduce: `PYTHONPATH=src python3 -c "from visfactory.evalharness import *"` —
see `report/` for the full methodology and evidence JSONs (`evidence/`).

## Why this design

Innodata's brief asks for *meaningful variation* with verified accuracy.
Programmatic generation gives unlimited variation for free; verifying answers
against pixels gives auditable accuracy for free. Both costs scale at ~zero
marginal cost, which is what a production task factory needs.
