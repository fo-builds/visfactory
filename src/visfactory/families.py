from __future__ import annotations
import numpy as np
from .spec import TaskSpec

CATEGORIES = ["steel", "cement", "timber", "glass", "bricks", "sand", "tiles", "copper",
              "lumber", "asphalt", "plaster", "gravel", "paint", "pipes", "rebar", "plywood"]
COLOR_POOL = [("red", "#D65F5F"), ("blue", "#4878CF"), ("green", "#59A14F"), ("orange", "#F28E2B"), ("purple", "#B07AA1")]
SHAPE_POOL = ["circle", "triangle", "square", "pentagon"]


def _qty(n: int, difficulty: str, rng) -> np.ndarray:
    """Positive integer values; harder = closer together."""
    base = rng.integers(20, 90, size=n)
    if difficulty == "easy":
        spread = rng.integers(8, 30, size=n) * rng.choice([-1, 1], size=n)
    elif difficulty == "medium":
        spread = rng.integers(2, 10, size=n) * rng.choice([-1, 1], size=n)
    else:
        spread = rng.integers(1, 4, size=n) * rng.choice([-1, 1], size=n)
    vals = np.clip(base + spread, 5, 120)
    return vals.astype(int)


def _distractors_from_values(vals: np.ndarray, truth: int, rng, k: int = 3) -> list[str]:
    """Distractors that look plausible: near-misses and label-swap reads."""
    cands = set()
    for v in vals:
        if v != truth:
            cands.add(int(v))
    while len(cands) < k + 2:
        delta = rng.integers(1, max(3, abs(truth) // 6 + 2))
        cands.add(int(np.clip(truth + rng.choice([-1, 1]) * delta, 1, 150)))
    picks = sorted(cands, key=lambda v: abs(v - truth))[:k + 1]
    picks = [p for p in picks if p != truth][:k]
    out = [str(p) for p in picks]
    while len(out) < k:
        out.append(str(truth + rng.integers(3, 12)))
    return out


def chart_value(seed: int, difficulty: str, mirror_of: str | None = None, mirror_swap=None) -> TaskSpec:
    """Bar chart: what is the value of category X? Mirror twins swap the labels
    between two bars: same picture family, the answer flips only if the model
    actually reads the image."""
    rng = np.random.default_rng(seed)
    n = {"easy": 3, "medium": 5, "hard": 6}[difficulty]
    cats = [CATEGORIES[i] for i in rng.choice(len(CATEGORIES), size=n, replace=False)]
    vals = _qty(n, difficulty, rng)
    qi = int(rng.integers(0, n))
    if mirror_swap is not None:
        i, j = mirror_swap
        cats[i], cats[j] = cats[j], cats[i]
    truth = int(vals[qi])
    ds = _distractors_from_values(vals, truth, rng)
    choices = [str(truth)] + ds
    rng.shuffle(choices)
    unit = rng.choice(["tonnes", "crates", "pallets"])
    image = {"kind": "bar_chart", "categories": cats, "values": [int(v) for v in vals],
             "ylabel": f"quantity ({unit})", "color": "#4878CF"}
    return TaskSpec(
        family="chart_value", seed=seed, difficulty=difficulty,
        image=image,
        question=f"According to the bar chart, how many {unit} of {cats[qi]} are recorded?",
        answer=str(truth), choices=choices, answer_index=choices.index(str(truth)),
        meta={"provenance": "computed from chart spec", "mirror_of": mirror_of,
              "mirrored_categories": list(mirror_swap) if mirror_swap else None,
              "full_values": {c: int(v) for c, v in zip(cats, vals)}},
    )


def count_objects(seed: int, difficulty: str) -> TaskSpec:
    """Scatter of colored shapes in a grid: how many of (color, shape)?"""
    rng = np.random.default_rng(seed)
    grid = 5
    n_kinds = {"easy": 3, "medium": 4, "hard": 5}[difficulty]
    colors = [COLOR_POOL[i] for i in rng.choice(len(COLOR_POOL), size=min(n_kinds, len(COLOR_POOL)), replace=False)]
    shapes = [SHAPE_POOL[i] for i in rng.choice(len(SHAPE_POOL), size=min(n_kinds, len(SHAPE_POOL)), replace=False)]
    pairs = [(c[0], s) for c in colors for s in shapes]
    rng.shuffle(pairs)
    pairs = pairs[:n_kinds]
    lo, hi = (2, 4) if difficulty == "easy" else ((3, 6) if difficulty == "medium" else (4, 8))
    counts = {(c, s): int(rng.integers(lo, hi + 1)) for (c, s) in pairs}
    total = sum(counts.values())
    if total > grid * grid - n_kinds:
        scale = (grid * grid - n_kinds - 1) / total
        counts = {k: max(1, int(v * scale)) for k, v in counts.items()}
    target = pairs[0]
    truth = counts[target]
    # distractors: counts of the other pairs + near-misses
    ds = []
    for (c, s) in pairs[1:]:
        if counts[(c, s)] != truth and str(counts[(c, s)]) not in ds:
            ds.append(str(counts[(c, s)]))
        if len(ds) >= 2:
            break
    for off in (-2, 3, -1, 4, 2, 5, -3, 6):
        if len(ds) >= 3:
            break
        d = truth + off
        if d > 0 and str(d) not in ds and str(d) != str(truth):
            ds.append(str(d))
    vals_seen = sorted({v for (c, s), v in counts.items() if v != truth})
    for v in vals_seen:
        if len(ds) >= 3:
            break
        if str(v) not in ds:
            ds.append(str(v))
    choices = [str(truth)] + ds[:3]
    rng.shuffle(choices)
    image = {"kind": "count_objects", "grid": grid, "colors": colors, "shapes": shapes, "counts": {f"{c}|{s}": v for (c, s), v in counts.items()}}
    image["counts"] = {f"{c}|{s}": v for (c, s), v in counts.items()}
    return TaskSpec(
        family="count_objects", seed=seed, difficulty=difficulty,
        image=image,
        question=f"How many {target[0]} {target[1]}s are in the image?",
        answer=str(truth), choices=choices, answer_index=choices.index(str(truth)),
        meta={"provenance": "computed from scene spec", "target": list(target), "counts": image["counts"]},
    )


def spatial_grid(seed: int, difficulty: str) -> TaskSpec:
    """Objects placed on a labeled grid: what is in the cell / relative position?"""
    rng = np.random.default_rng(seed)
    n = 3
    n_obj = {"easy": 3, "medium": 4, "hard": 4}[difficulty]
    cells = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(cells)
    shape = [SHAPE_POOL[i] for i in rng.choice(len(SHAPE_POOL), size=n_obj, replace=False)]
    color = [COLOR_POOL[i] for i in rng.choice(len(COLOR_POOL), size=n_obj, replace=False)]
    placements = [(cells[i][0], cells[i][1], shape[i], color[i][1]) for i in range(n_obj)]
    named = []
    for (pr, pc, pshape, phex) in placements:
        pname = f"{[cc[0] for cc in COLOR_POOL if cc[1] == phex][0]} {pshape}"
        named.append((pname, (pr, pc)))
    qi = int(rng.integers(0, n_obj))
    # question: what is directly above X? (row-1 same col); need a target with an object above or a valid "nothing" answer
    name_q, (qr, qc) = named[qi]
    above = [(nm, (r, c)) for nm, (r, c) in named if c == qc and r == qr - 1]
    side = [(nm, (r, c)) for nm, (r, c) in named if c == qc + 1 and r == qr]
    if above:
        truth = above[0][0]
        q = f"What object is directly above the {name_q} in the grid?"
        ds_pool = [nm for nm, _ in named if nm != truth]
    else:
        truth = "nothing"
        q = f"What object is directly above the {name_q} in the grid?"
        ds_pool = [nm for nm, _ in named]
    ds = []
    for cand in ds_pool:
        if cand != truth and cand not in ds:
            ds.append(cand)
        if len(ds) >= 3:
            break
    while len(ds) < 3:
        filler = f"{rng.choice(COLOR_POOL)[0]} {rng.choice(SHAPE_POOL)}"
        if filler != truth and filler not in ds:
            ds.append(filler)
    choices = [truth] + ds[:3]
    rng.shuffle(choices)
    image = {"kind": "spatial_grid", "grid": n, "placements": placements}
    return TaskSpec(
        family="spatial_grid", seed=seed, difficulty=difficulty,
        image=image, question=q, answer=truth, choices=choices, answer_index=choices.index(truth),
        meta={"provenance": "computed from placement spec", "placements": [list(p) for p in placements]},
    )


FAMILIES = {
    "chart_value": chart_value,
    "count_objects": count_objects,
    "spatial_grid": spatial_grid,
}
