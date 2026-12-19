"""Reading and writing examples.

One example is one line of JSON: what was asked (`prompt`) and the answer
you'd want (`completion`), each a list of chat messages. Three shapes are
accepted when reading:

    {"prompt": [...messages], "completion": [...messages]}   # written by this kit
    {"messages": [...]}                   # the answer is the trailing assistant message(s)
    {"prompt": "text", "completion": "text"}

Any other fields (an "id", a "meta" object with the customer or machine)
are kept as they are.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

ROLES = {"system", "user", "assistant", "tool"}


class FormatError(ValueError):
    """A line that isn't a usable example."""


@dataclass
class Example:
    id: str
    prompt: list[dict[str, Any]]
    completion: list[dict[str, Any]]
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def question(self) -> str:
        """The last user message: what a person would read first."""
        for message in reversed(self.prompt):
            if message.get("role") == "user":
                return text_of(message)
        return ""

    @property
    def answer(self) -> str:
        return "\n".join(text_of(m) for m in self.completion if m.get("role") == "assistant").strip()

    def prompt_text(self) -> str:
        return "\n".join(f"{m.get('role')}: {text_of(m)}" for m in self.prompt)

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "prompt": self.prompt, "completion": self.completion, **self.extra}


def text_of(message: dict[str, Any]) -> str:
    """A message's text, also when its content is a list of parts."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def _as_messages(value: Any, role: str, name: str) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"role": role, "content": value}]
    if isinstance(value, list) and all(isinstance(m, dict) for m in value):
        return value
    raise FormatError(f'"{name}" must be text or a list of messages')


def parse(obj: Any) -> Example:
    if not isinstance(obj, dict):
        raise FormatError("each line must be a JSON object")
    extra = {k: v for k, v in obj.items() if k not in ("id", "prompt", "completion", "messages")}

    if "messages" in obj:
        messages = _as_messages(obj["messages"], "user", "messages")
        cut = len(messages)
        while cut > 0 and messages[cut - 1].get("role") == "assistant":
            cut -= 1
        if cut == len(messages):
            raise FormatError("the last message must be the assistant's answer")
        prompt, completion = messages[:cut], messages[cut:]
    elif "prompt" in obj and "completion" in obj:
        prompt = _as_messages(obj["prompt"], "user", "prompt")
        completion = _as_messages(obj["completion"], "assistant", "completion")
    else:
        raise FormatError('needs "prompt" and "completion", or "messages"')

    raw_id = obj.get("id")
    example_id = str(raw_id) if raw_id not in (None, "") else content_id(prompt, completion)
    return Example(example_id, prompt, completion, extra)


def content_id(prompt: list[dict[str, Any]], completion: list[dict[str, Any]]) -> str:
    """A stable id from the content, for examples that came without one."""
    digest = hashlib.sha1(json.dumps([prompt, completion], sort_keys=True).encode("utf-8")).hexdigest()
    return f"ex-{digest[:10]}"


def read_lines(path: str | Path) -> Iterator[tuple[int, Any, str | None]]:
    """Yields (line number, parsed JSON or None, error or None). Blank lines are skipped."""
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield number, json.loads(line), None
            except json.JSONDecodeError as error:
                yield number, None, f"not valid JSON ({error.msg})"


def load(path: str | Path) -> list[Example]:
    """Every example in a file; stops at the first line that isn't usable."""
    examples = []
    for number, obj, error in read_lines(path):
        if error:
            raise FormatError(f"{path}, line {number}: {error}")
        try:
            examples.append(parse(obj))
        except FormatError as problem:
            raise FormatError(f"{path}, line {number}: {problem}") from None
    return examples


def write(path: str | Path, examples: Iterable[Example]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_json(), ensure_ascii=False) + "\n")
            count += 1
    return count


def get_path(obj: dict[str, Any], dotted: str) -> Any:
    """obj["meta"]["machine"] for "meta.machine"; None when any part is missing."""
    value: Any = obj
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


_SPACE = re.compile(r"\s+")
_EDGE = re.compile(r"^[\W_]+|[\W_]+$")


def normalise(text: str) -> str:
    """Lower case, single spaces, no punctuation at either end."""
    return _EDGE.sub("", _SPACE.sub(" ", text.lower()).strip())


def estimate_tokens(text: str) -> int:
    """About four characters a token for English. Use a tokenizer for exact counts."""
    return max(1, round(len(text) / 4))
