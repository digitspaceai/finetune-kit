"""Comparing the model in use (A) with a new one (B) on the locked test.

Every case lands in one of four piles: both right, newly fixed, newly broken,
both wrong. The newly broken pile is the one to read: a higher total can hide
a dangerous mistake. The method: https://digitspace.ai/learn/test-a-fine-tuned-model
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from math import comb
from pathlib import Path
from typing import Callable

from .data import Example, get_path, normalise

# ---------------------------------------------------------------- scoring


def _strip_fence(text: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return match.group(1) if match else text


def make_scorer(kind: str, pattern: str | None = None, fields: list[str] | None = None) -> Callable[[str, str], bool]:
    """A function (expected, answer) -> right?"""
    if kind == "exact":
        return lambda expected, answer: expected.strip() == answer.strip()
    if kind == "normalised":
        return lambda expected, answer: normalise(expected) == normalise(answer)
    if kind == "contains":
        return lambda expected, answer: normalise(expected) in normalise(answer)
    if kind == "extract":
        if not pattern:
            raise ValueError("--scorer extract needs --pattern")
        rx = re.compile(pattern, re.IGNORECASE)

        def extract(expected: str, answer: str) -> bool:
            want = rx.search(expected)
            if want is None:
                raise ValueError(f"--pattern finds nothing in the expected answer: {expected[:80]!r}")
            got = rx.search(answer)
            return got is not None and got.group(0).lower() == want.group(0).lower()

        return extract
    if kind == "json":

        def same_fields(expected: str, answer: str) -> bool:
            want = json.loads(_strip_fence(expected))
            try:
                got = json.loads(_strip_fence(answer))
            except json.JSONDecodeError:
                return False
            if not isinstance(got, dict):
                return False
            keys = fields or list(want)
            return all(got.get(k) == want.get(k) for k in keys)

        return same_fields
    raise ValueError(f"unknown scorer {kind!r}")


def load_answers(path: str | Path) -> dict[str, str | None]:
    """id -> answer text, or None where the request failed."""
    answers: dict[str, str | None] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                answers[str(row["id"])] = row.get("answer") if "error" not in row else None
    return answers


# ---------------------------------------------------------------- blind review


def blind_sheet(
    test: list[Example],
    answers_a: dict[str, str | None],
    answers_b: dict[str, str | None],
    sheet: str | Path,
    key: str | Path,
    seed: int = 7,
) -> int:
    """A CSV for people to grade without knowing which model wrote which answer."""
    rng = random.Random(seed)
    order: dict[str, dict[str, str]] = {}
    with open(sheet, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["case", "question", "expected", "answer_1", "answer_2", "answer_1_right", "answer_2_right", "note"]
        )
        for example in test:
            first, second = ("a", "b") if rng.random() < 0.5 else ("b", "a")
            order[example.id] = {"answer_1": first, "answer_2": second}
            pick = {"a": answers_a.get(example.id) or "(no answer)", "b": answers_b.get(example.id) or "(no answer)"}
            writer.writerow([example.id, example.question, example.answer, pick[first], pick[second], "", "", ""])
    Path(key).write_text(json.dumps(order, indent=1), encoding="utf-8", newline="\n")
    return len(test)


_YES = {"y", "yes", "1", "true", "right", "correct", "ok"}
_NO = {"n", "no", "0", "false", "wrong", "incorrect"}


def read_grades(sheet: str | Path, key: str | Path) -> tuple[dict[str, bool], dict[str, bool]]:
    order = json.loads(Path(key).read_text(encoding="utf-8"))
    right_a: dict[str, bool] = {}
    right_b: dict[str, bool] = {}
    with open(sheet, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            case = row["case"]
            for column in ("answer_1", "answer_2"):
                mark = row[f"{column}_right"].strip().lower()
                if mark in _YES:
                    value = True
                elif mark in _NO:
                    value = False
                else:
                    raise ValueError(f"case {case}: {column}_right is {mark!r}; use yes or no")
                (right_a if order[case][column] == "a" else right_b)[case] = value
    return right_a, right_b


# ---------------------------------------------------------------- the four piles


@dataclass
class Comparison:
    cases: list[Example]
    right_a: dict[str, bool]
    right_b: dict[str, bool]
    piles: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.piles = {"both right": [], "newly fixed": [], "newly broken": [], "both wrong": []}
        for example in self.cases:
            a, b = self.right_a[example.id], self.right_b[example.id]
            pile = "both right" if a and b else "newly fixed" if b else "newly broken" if a else "both wrong"
            self.piles[pile].append(example.id)

    @property
    def total_a(self) -> int:
        return sum(self.right_a[e.id] for e in self.cases)

    @property
    def total_b(self) -> int:
        return sum(self.right_b[e.id] for e in self.cases)


def mcnemar_p(fixed: int, broken: int) -> float:
    """Exact two-sided McNemar test on the cases that changed: how likely a split this
    uneven is if the two models were really equally good."""
    changed = fixed + broken
    if changed == 0:
        return 1.0
    tail = sum(comb(changed, i) for i in range(min(fixed, broken) + 1)) / 2**changed
    return min(1.0, 2 * tail)


def compare(
    test: list[Example],
    answers_a: dict[str, str | None],
    answers_b: dict[str, str | None],
    scorer: Callable[[str, str], bool],
) -> Comparison:
    missing = [e.id for e in test if e.id not in answers_a or e.id not in answers_b]
    if missing:
        raise ValueError(f"{len(missing)} test cases have no answer from one of the models, such as {missing[:3]}")
    right_a = {e.id: answers_a[e.id] is not None and scorer(e.answer, answers_a[e.id] or "") for e in test}
    right_b = {e.id: answers_b[e.id] is not None and scorer(e.answer, answers_b[e.id] or "") for e in test}
    return Comparison(test, right_a, right_b)


def _quote(text: str | None) -> str:
    if text is None:
        return "_(no answer: the request failed)_"
    return "\n".join("> " + line for line in (text.strip() or "(empty)").splitlines())


def render(
    result: Comparison,
    answers_a: dict[str, str | None],
    answers_b: dict[str, str | None],
    name_a: str = "Model in use",
    name_b: str = "New model",
    how: str = "",
    group: str | None = None,
) -> str:
    n = len(result.cases)
    by_id = {e.id: e for e in result.cases}
    fixed, broken = len(result.piles["newly fixed"]), len(result.piles["newly broken"])
    p = mcnemar_p(fixed, broken)

    out = [
        f"# {name_a} vs {name_b}",
        "",
        f"{n} locked test cases{', ' + how if how else ''}.",
        "",
        "| | Right | Wrong |",
        "|---|---:|---:|",
        f"| {name_a} | {result.total_a} | {n - result.total_a} |",
        f"| {name_b} | {result.total_b} | {n - result.total_b} |",
        "",
        "## The four piles",
        "",
        "| Both right | Newly fixed | Newly broken | Both wrong |",
        "|---:|---:|---:|---:|",
        "| " + " | ".join(str(len(result.piles[k])) for k in result.piles) + " |",
        "",
        f"{fixed} fixed and {broken} broken: a net change of {fixed - broken:+d}.",
        "",
        f"**Could it be luck?** On the {fixed + broken} cases that changed, an exact McNemar test gives "
        f"p = {p:.3g}. "
        + (
            "Below 0.05: the difference is unlikely to be chance."
            if p < 0.05
            else "At 0.05 or above: this difference could easily be chance."
        ),
        "",
        f"With {n} cases, one case is {100 / n:.1f} points.",
    ]
    if n < 100:
        out += ["", "**Fewer than 100 cases:** treat this as a hint, not a decision."]

    if group:
        groups: dict[str, list[Example]] = defaultdict(list)
        for example in result.cases:
            groups[str(get_path(example.to_json(), group))].append(example)
        out += [
            "",
            f"## By {group}",
            "",
            f"| {group} | Cases | {name_a} right | {name_b} right | Newly broken |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, items in sorted(groups.items()):
            a = sum(result.right_a[e.id] for e in items)
            b = sum(result.right_b[e.id] for e in items)
            hurt = sum(e.id in result.piles["newly broken"] for e in items)
            out.append(f"| {name} | {len(items)} | {a} | {b} | {hurt} |")

    out += ["", f"## Newly broken: read every one ({broken})", ""]
    if not broken:
        out.append("None.")
    for case in result.piles["newly broken"]:
        example = by_id[case]
        out += [
            f"### {case}",
            "",
            "**Question**",
            "",
            _quote(example.question),
            "",
            "**Expected**",
            "",
            _quote(example.answer),
            "",
            f"**{name_a}** (right)",
            "",
            _quote(answers_a[case]),
            "",
            f"**{name_b}** (wrong)",
            "",
            _quote(answers_b[case]),
            "",
        ]

    out += ["", f"## Newly fixed ({fixed})", ""]
    out += [f"- `{case}`: {by_id[case].question[:100]}" for case in result.piles["newly fixed"]] or ["None."]

    out += [
        "",
        "## Decision",
        "",
        "- [ ] Every newly broken case has been read",
        "- Release or hold, and why:",
        "- Decided by:",
        "- Date:",
        f"- Version: {name_b}",
        "",
        "Keep the old version ready after release.",
        "",
    ]
    return "\n".join(out)
