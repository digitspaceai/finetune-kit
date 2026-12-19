"""Splitting into test, check and train, so the test stays honest.

- test:  locked away, used only to decide between versions.
- check: about a tenth of the rest, watched during training to know when to stop.
- train: everything else.

Examples that share a group (a customer, a machine, a month) always land in
the same split, so near-copies can't be on both sides. Without a group,
examples with the same question are kept together.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from .check import TEST_MINIMUM
from .data import Example, get_path, normalise


@dataclass
class SplitReport:
    sizes: dict[str, int] = field(default_factory=dict)
    groups: dict[str, int] = field(default_factory=dict)
    ungrouped: int = 0
    warnings: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            f"{name:5}  {self.sizes[name]:>6} examples  {self.groups[name]:>5} groups"
            for name in ("test", "check", "train")
        ]
        if self.ungrouped:
            lines.append(f"{self.ungrouped} examples had no group value and were each treated as their own group")
        lines.extend(f"WARNING  {w}" for w in self.warnings)
        return "\n".join(lines)


def _group_key(example: Example, group: str | None) -> str | None:
    if group is None:
        return "q:" + normalise(example.prompt_text())
    value = get_path(example.to_json(), group)
    return None if value in (None, "") else f"g:{value}"


def split(
    examples: list[Example],
    test: float = 200,
    check: float = 0.1,
    group: str | None = None,
    seed: int = 13,
) -> tuple[dict[str, list[Example]], SplitReport]:
    """`test` is a count (200) or a share (0.2); `check` is a share of what's left."""
    report = SplitReport()
    buckets: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        key = _group_key(example, group)
        if key is None:
            report.ungrouped += 1
            key = f"id:{example.id}"
        buckets[key].append(example)

    keys = sorted(buckets)
    random.Random(seed).shuffle(keys)

    total = len(examples)
    test_target = round(test * total) if test < 1 else int(test)
    if test_target >= total:
        raise ValueError(f"the test set ({test_target}) must be smaller than the data ({total})")

    parts: dict[str, list[Example]] = {"test": [], "check": [], "train": []}
    counts = {"test": 0, "check": 0, "train": 0}
    remaining = []
    for key in keys:
        if len(parts["test"]) < test_target:
            parts["test"].extend(buckets[key])
            counts["test"] += 1
        else:
            remaining.append(key)

    check_target = round(check * sum(len(buckets[k]) for k in remaining))
    taken = 0
    for key in remaining:
        name = "check" if taken < check_target else "train"
        if name == "check":
            taken += len(buckets[key])
        parts[name].extend(buckets[key])
        counts[name] += 1

    report.sizes = {name: len(items) for name, items in parts.items()}
    report.groups = counts
    if report.sizes["test"] < TEST_MINIMUM:
        report.warnings.append(
            f"the test set has {report.sizes['test']} examples; with fewer than {TEST_MINIMUM}, "
            "a difference of a few points can be luck"
        )
    if report.sizes["test"] > test_target * 1.2 and group:
        report.warnings.append("some groups are large, so the test set came out bigger than asked")
    if not parts["check"]:
        report.warnings.append("the check set is empty; training can't tell when to stop")
    return parts, report
