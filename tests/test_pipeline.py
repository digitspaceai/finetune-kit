import json

import pytest

from finetune_kit.check import check
from finetune_kit.clean import clean
from finetune_kit.compare import compare, make_scorer, mcnemar_p, read_grades, blind_sheet
from finetune_kit.data import FormatError, load, parse
from finetune_kit.split import split


def example(i, question, answer, **meta):
    return {
        "id": f"c{i}",
        "prompt": [{"role": "user", "content": question}],
        "completion": [{"role": "assistant", "content": answer}],
        "meta": meta,
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# ------------------------------------------------------------------ data


def test_reads_the_three_shapes():
    a = parse({"prompt": "Hi", "completion": "Hello"})
    b = parse({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]})
    c = parse(example(1, "Hi", "Hello"))
    assert a.question == b.question == c.question == "Hi"
    assert a.answer == b.answer == c.answer == "Hello"
    assert a.id == b.id  # the same content gets the same id


def test_messages_must_end_with_an_answer():
    with pytest.raises(FormatError):
        parse({"messages": [{"role": "user", "content": "Hi"}]})


def test_load_names_the_bad_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"prompt": "a", "completion": "b"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(FormatError, match="line 2"):
        load(path)


# ------------------------------------------------------------------ check and clean


def test_check_finds_problems(tmp_path):
    path = write_jsonl(
        tmp_path / "d.jsonl",
        [
            example(1, "E17 on PK-1", "R4-3.2"),
            example(2, "E17 on PK-1", "R4-3.2"),  # duplicate
            example(3, "E21 on PK-2", "R4-5.1"),
            example(4, "E21 on PK-2", "R9-9.9"),  # conflict
            example(5, "mail me at a.b@example.com", "ok"),
            example(6, "no answer here", ""),
        ],
    )
    report = check(path)
    text = " ".join(i.message for i in report.issues)
    assert "empty answer" in text
    assert "1 exact duplicates" in text
    assert "1 questions have different answers" in text
    assert "personal data in 1 examples" in text
    assert report.errors


def test_clean_scrubs_and_dedupes():
    rows = [
        parse(example(1, "call +65 9123 4567", "ok")),
        parse(example(2, "call +65 9123 4567", "ok")),
        parse(example(3, "empty", "")),
    ]
    kept, report = clean(rows)
    assert [e.id for e in kept] == ["c1"]
    assert kept[0].question == "call [PHONE]"
    assert report.duplicates == ["c2"] and report.empty == ["c3"]


# ------------------------------------------------------------------ split


def test_split_keeps_groups_together():
    rows = [parse(example(i, f"q{i}", "a", machine=f"M{i % 10}")) for i in range(200)]
    parts, report = split(rows, test=40, check=0.1, group="meta.machine")
    machines = {name: {e.extra["meta"]["machine"] for e in items} for name, items in parts.items()}
    assert not machines["test"] & machines["train"]
    assert not machines["test"] & machines["check"]
    assert not machines["check"] & machines["train"]
    assert sum(report.sizes.values()) == 200
    assert report.sizes["test"] >= 40


def test_split_without_groups_keeps_identical_questions_together():
    rows = [parse(example(i, "same question" if i < 5 else f"q{i}", "a")) for i in range(50)]
    parts, _ = split(rows, test=10)
    sides = [name for name, items in parts.items() if any(e.question == "same question" for e in items)]
    assert len(sides) == 1


def test_split_is_repeatable():
    rows = [parse(example(i, f"q{i}", "a")) for i in range(100)]
    first, _ = split(rows, test=20, seed=1)
    second, _ = split(rows, test=20, seed=1)
    assert [e.id for e in first["test"]] == [e.id for e in second["test"]]


# ------------------------------------------------------------------ compare


def test_four_piles_and_luck():
    test = [parse(example(i, f"q{i}", "R1-1.1")) for i in range(6)]
    a = {"c0": "R1-1.1", "c1": "R1-1.1", "c2": "R1-1.1", "c3": "R2-2.2", "c4": "R2-2.2", "c5": "R2-2.2"}
    b = {"c0": "R1-1.1", "c1": "R1-1.1", "c2": "R9-9.9", "c3": "R1-1.1", "c4": "R1-1.1", "c5": "R2-2.2"}
    result = compare(test, a, b, make_scorer("extract", r"R\d-\d\.\d"))
    assert {k: len(v) for k, v in result.piles.items()} == {
        "both right": 2,
        "newly fixed": 2,
        "newly broken": 1,
        "both wrong": 1,
    }
    assert (result.total_a, result.total_b) == (3, 4)


def test_failed_requests_count_as_wrong():
    test = [parse(example(0, "q", "yes"))]
    result = compare(test, {"c0": "yes"}, {"c0": None}, make_scorer("normalised"))
    assert result.piles["newly broken"] == ["c0"]


def test_mcnemar():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(18, 3) < 0.01  # the worked example on digitspace.ai
    assert mcnemar_p(5, 2) > 0.05


def test_json_scorer():
    score = make_scorer("json", fields=["category"])
    assert score('{"category": "billing", "urgent": true}', '```json\n{"category": "billing"}\n```')
    assert not score('{"category": "billing"}', "not json")


def test_blind_round_trip(tmp_path):
    test = [parse(example(i, f"q{i}", "right")) for i in range(4)]
    a = {f"c{i}": "right" for i in range(4)}
    b = {f"c{i}": "wrong" for i in range(4)}
    sheet, key = tmp_path / "review.csv", tmp_path / "key.json"
    blind_sheet(test, a, b, sheet, key)

    lines = sheet.read_text(encoding="utf-8-sig").splitlines()
    graded = [lines[0]]
    for line in lines[1:]:
        cells = line.split(",")
        cells[5] = "yes" if cells[3] == "right" else "no"
        cells[6] = "yes" if cells[4] == "right" else "no"
        graded.append(",".join(cells))
    sheet.write_text("\n".join(graded) + "\n", encoding="utf-8")

    right_a, right_b = read_grades(sheet, key)
    assert all(right_a.values()) and not any(right_b.values())
