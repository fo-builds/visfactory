# VisFactory evaluation report

## Method

1. **Dataset build.** `build.py` generates 144 tasks from explicit scene specs
   (3 families × difficulties), renders each image deterministically with
   Pillow, computes the ground-truth answer and distractors from the same spec,
   and writes a manifest with image and spec SHA-256 hashes.
2. **Verification gate.** `verify.py` re-reads every rendered image with
   classical image processing (color filtering + connected components + pixel
   geometry), re-derives each answer from pixels only, and requires
   agreement with the spec-derived answer. Result: 144/144 verified.
3. **Blind eval.** Same model, text-only: question + choices, no image. 60-task
   stratified sample (20 per family). Log: `evidence/blind_subq.jsonl`.
4. **Vision eval.** Same model and sample, image attached. Log:
   `evidence/vision_subq.jsonl`.

## Results

| eval | n | accuracy | by family (chart_value / count_objects / spatial_grid) |
|---|---|---|---|
| blind (text only) | 60 | 18.3% | 15% / 30% / 10% |
| vision | 60 | **96.7%** | 100% / 100% / 90% |
| chance | — | 25% | — |

The blind baseline lands below chance: the distractors and choice text give
nothing away, so a text-only model can only guess. Under vision, the same
model nearly saturates the set. The gap is the evaluation signal: tasks
require actually looking, and the factory can keep generating verified
variations (family parameters, difficulty, seed) at zero labeling cost.

## Reproduce

```
PYTHONPATH=src python3 - <<'PY'
import json
from visfactory.evalharness import load_tasks, run_eval_parallel
tasks = load_tasks("dataset")
key = json.load(open("path/to/subq_account.json"))
summary, rows = run_eval_parallel("subq-savant-1.4 (vision)", "https://api.subq.ai/v1",
    key["api_key"], "subq-savant-1.4", tasks[:60], with_image=True, workers=8)
print(summary)
PY
```

## Known limits

- 3 families shipped for the submission; the family generator interface is
  open-ended (`families.py`) and is where scale-up happens.
- 2 of 60 vision responses were unparseable and counted incorrect.
