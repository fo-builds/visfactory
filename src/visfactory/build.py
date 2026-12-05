"""Build CLI: generate the verified dataset. Run: python -m visfactory.build"""
from __future__ import annotations
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from visfactory.families import FAMILIES
from visfactory.spec import TaskSpec
from visfactory.render import render, sha256
from visfactory.verify import verify_task

SEED_BASE = 1000


def make_twins(pool_size_per_cell: int = 2):
    """Generate chart_value tasks in mirrored pairs: pair (i, i+pool) with the
    two probed bars' labels swapped. Different seeds -> different data."""
    tasks = []
    n = pool_size_per_cell
    cells = [("easy", 0), ("medium", 1), ("hard", 2)]
    idx = 0
    for diff, _ in cells:
        for k in range(n):
            seed = SEED_BASE + idx * 10 + 1
            twin_seed = SEED_BASE + idx * 10 + 2
            base = FAMILIES["chart_value"](seed, diff)
            # mirror twin: swap labels of the two bars that make the pair ambiguous
            swap = (0, len(base.image["categories"]) - 1)
            twin = FAMILIES["chart_value"](twin_seed, diff, mirror_of=None, mirror_swap=swap)
            tasks.append((f"chart_value_{diff}_{k}a", base))
            tasks.append((f"chart_value_{diff}_{k}b", twin))
            idx += 1
    return tasks


def build(out_dir: str = "dataset", per_cell: int = 8, with_twins: bool = True) -> dict:
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    tasks = []
    for fam, fn in FAMILIES.items():
        if fam == "chart_value":
            continue
        for diff in ("easy", "medium", "hard"):
            for k in range(per_cell):
                seed = SEED_BASE + hash((fam, diff, k)) % 90000
                tasks.append((f"{fam}_{diff}_{k}", fn(seed, diff)))
    tasks.extend(make_twins(per_cell))
    records = []
    failed = []
    for tid, spec in tasks:
        probs = verify_task(spec)
        if probs:
            failed.append({"id": tid, "problems": probs})
            continue
        png = render(spec.image, spec.seed)
        img_rel = f"images/{tid}.png"
        with open(os.path.join(out_dir, img_rel), "wb") as f:
            f.write(png)
        rec = spec.to_record(tid, img_rel)
        rec["image_sha256"] = sha256(png)
        records.append(rec)
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "generator_version": __import__("visfactory").__version__,
        "n_tasks": len(records),
        "n_failed_verification": len(failed),
        "families": {},
        "tasks_failed": failed,
    }
    for r in records:
        manifest["families"].setdefault(r["family"], {}).setdefault(r["difficulty"], 0)
        manifest["families"][r["family"]][r["difficulty"]] += 1
    with open(os.path.join(out_dir, "tasks.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--per-cell", type=int, default=8)
    args = ap.parse_args()
    m = build(args.out, args.per_cell)
    print(json.dumps({k: m[k] for k in ("n_tasks", "n_failed_verification", "families")}, indent=2))
