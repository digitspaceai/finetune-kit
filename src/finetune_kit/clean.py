"""Cleaning: personal data out, duplicates and empty examples gone."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .data import Example, normalise, text_of
from .pii import Scrubber


@dataclass
class CleanReport:
    kept: int = 0
    empty: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    replaced: Counter[str] = field(default_factory=Counter)
    changed: int = 0

    def render(self) -> str:
        lines = [f"kept {self.kept} examples"]
        if self.replaced:
            kinds = ", ".join(
                f"{count} {kind.lower().replace('_', ' ')}" for kind, count in self.replaced.most_common()
            )
            lines.append(f"replaced personal data in {self.changed} examples: {kinds}")
        if self.duplicates:
            lines.append(f"removed {len(self.duplicates)} exact duplicates")
        if self.empty:
            lines.append(f"removed {len(self.empty)} examples with no question or no answer")
        lines.append("Names aren't found automatically: pass --names, or have a person read the data.")
        return "\n".join(lines)


def clean(examples: list[Example], scrubber: Scrubber | None = None) -> tuple[list[Example], CleanReport]:
    scrubber = scrubber or Scrubber()
    report = CleanReport()
    seen: set[tuple[str, str]] = set()
    kept: list[Example] = []

    for example in examples:
        found: Counter[str] = Counter()
        for message in example.prompt + example.completion:
            if isinstance(message.get("content"), str):
                message["content"], hits = scrubber.scrub(message["content"])
            else:
                hits = Counter()
                for part in message.get("content") or []:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        part["text"], more = scrubber.scrub(part["text"])
                        hits += more
            found += hits
        if found:
            report.replaced += found
            report.changed += 1

        if not example.question.strip() or not example.answer:
            report.empty.append(example.id)
            continue

        key = (normalise(example.prompt_text()), normalise(example.answer))
        if key in seen:
            report.duplicates.append(example.id)
            continue
        seen.add(key)
        kept.append(example)

    report.kept = len(kept)
    return kept, report


__all__ = ["clean", "CleanReport", "text_of"]
