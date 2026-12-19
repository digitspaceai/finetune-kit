"""Checking a dataset before anything else touches it."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .data import ROLES, FormatError, estimate_tokens, get_path, normalise, parse, read_lines, text_of
from .pii import Scrubber

# Rough starting points, from https://digitspace.ai/learn/fine-tuning-data
PER_LABEL_MINIMUM = 50
TEST_MINIMUM = 100


@dataclass
class Issue:
    level: str  # "error" or "warning"
    message: str
    where: list[str] = field(default_factory=list)  # line numbers or ids, a few at most


@dataclass
class Report:
    path: str
    examples: int = 0
    issues: list[Issue] = field(default_factory=list)
    labels: Counter[str] = field(default_factory=Counter)
    personal: Counter[str] = field(default_factory=Counter)
    longest_tokens: int = 0

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    def add(self, level: str, message: str, where: list[str] | None = None) -> None:
        self.issues.append(Issue(level, message, (where or [])[:5]))


def check(path: str | Path, max_tokens: int = 4096, label: str | None = None) -> Report:
    report = Report(str(path))
    scrubber = Scrubber()
    bad: dict[str, list[str]] = defaultdict(list)
    by_prompt: dict[str, list[tuple[str, str]]] = defaultdict(list)
    ids: Counter[str] = Counter()
    long_ones: list[str] = []
    with_personal: list[str] = []

    for number, obj, error in read_lines(path):
        where = f"line {number}"
        if error:
            bad[error].append(where)
            continue
        try:
            example = parse(obj)
        except FormatError as problem:
            bad[str(problem)].append(where)
            continue

        report.examples += 1
        ids[example.id] += 1

        roles = {m.get("role") for m in example.prompt + example.completion}
        if not roles <= ROLES:
            bad[f"unknown role {sorted(r for r in roles - ROLES if r)}"].append(where)
        if any(m.get("role") != "assistant" for m in example.completion):
            bad["the answer must contain only assistant messages"].append(where)
        if not example.question.strip():
            bad["no question: the prompt has no user message with text"].append(where)
        if not example.answer:
            bad["empty answer"].append(where)

        whole = example.prompt_text() + "\n" + example.answer
        tokens = estimate_tokens(whole)
        report.longest_tokens = max(report.longest_tokens, tokens)
        if tokens > max_tokens:
            long_ones.append(where)

        found: Counter[str] = Counter()
        for message in example.prompt + example.completion:
            found += scrubber.find(text_of(message))
        if found:
            report.personal += found
            with_personal.append(where)

        by_prompt[normalise(example.prompt_text())].append((where, normalise(example.answer)))

        if label:
            value = get_path(example.to_json(), label)
            report.labels[str(value) if value is not None else "(none)"] += 1

    for message, places in bad.items():
        report.add("error", f"{message} ({len(places)})", places)

    repeated = [n for n, count in ids.items() if count > 1]
    if repeated:
        report.add("error", f"{len(repeated)} ids are used more than once", repeated)

    duplicates, conflicts = [], []
    for rows in by_prompt.values():
        if len(rows) < 2:
            continue
        if len({answer for _, answer in rows}) == 1:
            duplicates.extend(where for where, _ in rows[1:])
        else:
            conflicts.append(", ".join(where for where, _ in rows))
    if duplicates:
        report.add("warning", f"{len(duplicates)} exact duplicates (`ftk clean` removes them)", duplicates)
    if conflicts:
        report.add(
            "warning",
            f"{len(conflicts)} questions have different answers: settle which is right before training",
            conflicts,
        )
    if long_ones:
        report.add("warning", f"{len(long_ones)} examples are longer than about {max_tokens} tokens", long_ones)
    if with_personal:
        kinds = ", ".join(f"{count} {kind.lower().replace('_', ' ')}" for kind, count in report.personal.most_common())
        report.add(
            "warning", f"personal data in {len(with_personal)} examples ({kinds}): run `ftk clean`", with_personal
        )

    if label:
        small = [f"{name} ({count})" for name, count in report.labels.items() if count < PER_LABEL_MINIMUM]
        if small:
            report.add(
                "warning",
                f"{len(small)} groups have fewer than {PER_LABEL_MINIMUM} examples; aim for 50 to 100 in each",
                small,
            )

    return report


def render(report: Report) -> str:
    lines = [f"{report.path}: {report.examples} examples, longest about {report.longest_tokens} tokens"]
    if report.labels:
        lines.append("groups: " + ", ".join(f"{k} {v}" for k, v in report.labels.most_common()))
    for issue in report.issues:
        where = f"  [{'; '.join(issue.where)}{' ...' if len(issue.where) == 5 else ''}]" if issue.where else ""
        lines.append(f"{issue.level.upper():8} {issue.message}{where}")
    if not report.issues:
        lines.append("OK       no problems found")
    return "\n".join(lines)
