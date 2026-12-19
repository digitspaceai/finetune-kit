"""Getting a model's answers to the test set, from any OpenAI-compatible API.

That covers a model you serve yourself with vLLM, a hosted API such as
DigitSpace, OpenAI, or anything else that takes /chat/completions. Answers are
written as they arrive, so a run that stops can be started again and only
the missing cases are asked.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .data import Example

KEY_VARIABLES = ("FTK_API_KEY", "DIGITSPACE_API_KEY", "OPENAI_API_KEY")


def api_key() -> str | None:
    for name in KEY_VARIABLES:
        if os.environ.get(name):
            return os.environ[name]
    return None


def chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    key: str | None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: float = 180,
    attempts: int = 4,
    extra_body: dict[str, Any] | None = None,
) -> str:
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    payload.update(extra_body or {})
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    url = base_url.rstrip("/") + "/chat/completions"

    for attempt in range(attempts):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                reply = json.loads(response.read().decode("utf-8"))
            return (reply["choices"][0]["message"].get("content") or "").strip()
        except urllib.error.HTTPError as error:
            retry = error.code == 429 or error.code >= 500
            detail = error.read().decode("utf-8", "replace")[:300]
            if not retry or attempt == attempts - 1:
                raise RuntimeError(f"HTTP {error.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == attempts - 1:
                raise RuntimeError(f"can't reach {url}: {error}") from None
        time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if "answer" in row:
                    ids.add(str(row["id"]))
    return ids


def run(
    examples: list[Example],
    base_url: str,
    model: str,
    out: str | Path,
    key: str | None = None,
    workers: int = 4,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    system: str | None = None,
    extra_body: dict[str, Any] | None = None,
    progress=print,
) -> tuple[int, int]:
    """Asks every example not yet answered in `out`. Returns (answered, failed)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out)
    todo = [e for e in examples if e.id not in skip]
    if skip:
        progress(f"{len(skip)} already answered in {out}; asking the other {len(todo)}")

    lock = threading.Lock()
    answered = failed = 0

    def ask(example: Example) -> dict[str, Any]:
        messages = [{"role": m["role"], "content": m.get("content", "")} for m in example.prompt]
        if system:
            messages = [{"role": "system", "content": system}] + [m for m in messages if m["role"] != "system"]
        started = time.monotonic()
        try:
            text = chat(base_url, model, messages, key, temperature, max_tokens, extra_body=extra_body)
            return {"id": example.id, "model": model, "answer": text, "seconds": round(time.monotonic() - started, 2)}
        except RuntimeError as error:
            return {"id": example.id, "model": model, "error": str(error)}

    with open(out, "a", encoding="utf-8", newline="\n") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(ask, example) for example in todo]
        for number, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            with lock:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            if "error" in row:
                failed += 1
                progress(f"[{number}/{len(todo)}] {row['id']}: {row['error']}")
            else:
                answered += 1
                if number % 25 == 0 or number == len(todo):
                    progress(f"[{number}/{len(todo)}] answered")
    return answered, failed
