from __future__ import annotations
"""Verification gates: prove validity by running code, not by claiming it."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from visfactory.render import render, sha256
from visfactory.spec import validate_spec


def verify_task(s) -> list:
    """V1 structural, V2 deterministic render, V3 oracle-vs-spec consistency."""
    problems = list(validate_spec(s))
    try:
        png1 = render(s.image, s.seed)
        png2 = render(s.image, s.seed)
        if sha256(png1) != sha256(png2):
            problems.append("render not deterministic")
        if len(png1) < 2000:
            problems.append("render suspiciously small")
    except Exception as e:
        problems.append(f"render failed: {e}")
    if s.choices.count(s.answer) != 1:
        problems.append("answer not unique in choices")
    if s.family == "chart_value" and "full_values" in s.meta:
        vals = s.meta["full_values"]
        named = [c for c in vals if c in s.question]
        if len(named) != 1:
            problems.append("question does not name exactly one category")
        elif str(vals[named[0]]) != s.answer:
            problems.append("answer does not match the named bar's spec value")
    if s.family == "count_objects" and "counts" in s.meta:
        tgt = s.meta.get("target")
        key = f"{tgt[0]}|{tgt[1]}" if tgt else None
        if key and str(s.meta["counts"].get(key)) != s.answer:
            problems.append("answer does not match scene spec count")
    return problems
