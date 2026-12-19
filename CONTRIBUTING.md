# Contributing

Fixes, new personal-data patterns and new scorers are welcome.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

- The data, check, clean, split, answer and compare steps use only the
  standard library. Keep it that way: training is the only step with
  dependencies.
- A new personal-data pattern needs tests for what it finds **and** for
  ordinary text it must leave alone (dates, fault codes, serial numbers,
  prices).
- Use made-up data in tests and examples. Never real tickets, names or
  numbers.
