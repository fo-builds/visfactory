from __future__ import annotations
from dataclasses import dataclass, field, asdict
import hashlib, json
from typing import Any, Dict, List, Optional


@dataclass
class TaskSpec:
    """The single source of truth for a visual task.

    The renderer draws exactly what the spec says; the answer oracle computes
    the correct answer and distractors from the same spec. A task is valid
    only if rendering is deterministic and the oracle is self-consistent.
    """
    family: str                     # generator family id, e.g. "chart_value"
    seed: int                       # exact RNG seed for the whole task
    difficulty: str                 # easy | medium | hard
    image: Dict[str, Any]           # renderer input (everything needed to draw)
    question: str                   # question template rendered with facts
    answer: str                     # ground-truth answer string
    choices: List[str]              # answer choices; exactly one equals answer
    answer_index: int               # index of the correct choice
    twins: List[str] = field(default_factory=list)   # mirror-twin task ids
    meta: Dict[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_record(self, task_id: str, image_path: str) -> Dict[str, Any]:
        return {
            "id": task_id,
            "family": self.family,
            "difficulty": self.difficulty,
            "seed": self.seed,
            "image": image_path,
            "question": self.question,
            "choices": self.choices,
            "answer_index": self.answer_index,
            "answer": self.answer,
            "twins": self.twins,
            "spec_sha256": self.digest(),
            "generator_version": __import__("visfactory").__version__,
            "meta": self.meta,
        }


def validate_spec(s: TaskSpec) -> List[str]:
    """Return a list of structural problems (empty = structurally valid)."""
    problems = []
    if s.answer not in s.choices:
        problems.append("answer missing from choices")
    if len(set(s.choices)) != len(s.choices):
        problems.append("duplicate choices")
    if len(s.choices) < 2:
        problems.append("needs at least 2 choices")
    if s.choices[s.answer_index] != s.answer:
        problems.append("answer_index does not point at answer")
    if s.difficulty not in ("easy", "medium", "hard"):
        problems.append(f"bad difficulty {s.difficulty}")
    if not s.question or not s.answer:
        problems.append("empty question/answer")
    return problems
