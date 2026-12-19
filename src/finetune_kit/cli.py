"""ftk: check, clean, split, train, answer, blind, compare."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .data import FormatError, load, write


def _check(args: argparse.Namespace) -> int:
    from .check import check, render

    report = check(args.file, max_tokens=args.max_tokens, label=args.label)
    print(render(report))
    return 1 if report.errors else 0


def _clean(args: argparse.Namespace) -> int:
    from .clean import clean
    from .pii import Scrubber

    names: list[str] = []
    if args.names:
        names = Path(args.names).read_text(encoding="utf-8").splitlines()
    kept, report = clean(load(args.file), Scrubber(names))
    write(args.out, kept)
    print(report.render())
    print(f"written to {args.out}")
    return 0


def _split(args: argparse.Namespace) -> int:
    from .split import split

    parts, report = split(load(args.file), test=args.test, check=args.check, group=args.group, seed=args.seed)
    out = Path(args.out)
    for name, items in parts.items():
        write(out / f"{name}.jsonl", items)
    print(report.render())
    print(f"written to {out}/test.jsonl, check.jsonl and train.jsonl")
    print("Lock test.jsonl away: it's only for deciding between versions, never for training.")
    return 0


def _train(args: argparse.Namespace) -> int:
    from .train import TrainSettings, serve_hint, train

    settings = TrainSettings(
        base=args.base,
        out=args.out,
        rank=args.rank,
        alpha=args.alpha,
        learning_rate=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        qlora=args.qlora,
        seed=args.seed,
    )
    out = train(load(args.train), load(args.check), settings)
    print(f"saved the add-on to {out}")
    print(serve_hint(settings.base, out))
    return 0


def _answer(args: argparse.Namespace) -> int:
    from .answer import KEY_VARIABLES, api_key, run

    key = api_key()
    if key is None and not args.no_key:
        print(f"No API key found in {', '.join(KEY_VARIABLES)}. Pass --no-key for a local server without one.")
        return 2
    answered, failed = run(
        load(args.file),
        base_url=args.base_url,
        model=args.model,
        out=args.out,
        key=key,
        workers=args.workers,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        system=Path(args.system).read_text(encoding="utf-8") if args.system else None,
        extra_body=json.loads(args.extra_body) if args.extra_body else None,
    )
    print(f"{answered} answered, {failed} failed; written to {args.out}")
    if failed:
        print("Run the same command again to retry the failed ones.")
    return 1 if failed else 0


def _blind(args: argparse.Namespace) -> int:
    from .compare import blind_sheet, load_answers

    count = blind_sheet(load(args.test), load_answers(args.a), load_answers(args.b), args.out, args.key, seed=args.seed)
    print(f"{count} cases written to {args.out}. Keep {args.key} away from the people grading.")
    print("Fill answer_1_right and answer_2_right with yes or no, then run `ftk compare ... --grades`.")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from .compare import compare, load_answers, make_scorer, read_grades, render, Comparison

    test = load(args.test)
    answers_a, answers_b = load_answers(args.a), load_answers(args.b)
    if args.grades:
        if not args.key:
            print("--grades needs --key, the file `ftk blind` wrote.")
            return 2
        right_a, right_b = read_grades(args.grades, args.key)
        result = Comparison([e for e in test if e.id in right_a], right_a, right_b)
        how = "graded blind by people"
    else:
        fields = args.fields.split(",") if args.fields else None
        result = compare(test, answers_a, answers_b, make_scorer(args.scorer, args.pattern, fields))
        how = f"scored with `{args.scorer}`" + (f" on `{args.pattern}`" if args.pattern else "")
    names = args.names.split(",") if args.names else ["Model in use", "New model"]
    report = render(result, answers_a, answers_b, names[0], names[1], how=how, group=args.group)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8", newline="\n")
        print(f"report written to {args.out}")
    piles = "  ".join(f"{name}: {len(ids)}" for name, ids in result.piles.items())
    print(f"{names[0]} {result.total_a}/{len(result.cases)} right, {names[1]} {result.total_b}/{len(result.cases)}")
    print(piles)
    if result.piles["newly broken"]:
        print("Read every newly broken case before deciding.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ftk",
        description="From raw examples to a fine-tuned model you've tested. https://github.com/digitspaceai/finetune-kit",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("check", help="find format errors, duplicates, conflicts, long examples, personal data")
    p.add_argument("file")
    p.add_argument("--max-tokens", type=int, default=4096, help="flag examples longer than this (estimated)")
    p.add_argument("--label", help="field to count examples by, such as meta.category")
    p.set_defaults(run=_check)

    p = commands.add_parser("clean", help="replace personal data, drop duplicates and empty examples")
    p.add_argument("file")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--names", help="a file with one name per line to replace with [NAME]")
    p.set_defaults(run=_clean)

    p = commands.add_parser("split", help="split into test, check and train")
    p.add_argument("file")
    p.add_argument("-o", "--out", required=True, help="a folder")
    p.add_argument("--test", type=float, default=200, help="test size: a count (200) or a share (0.2)")
    p.add_argument("--check", type=float, default=0.1, help="share of the rest watched during training")
    p.add_argument("--group", help="keep examples with the same value together, such as meta.customer")
    p.add_argument("--seed", type=int, default=13)
    p.set_defaults(run=_split)

    p = commands.add_parser("train", help="train a LoRA add-on (needs the [train] extra and a GPU)")
    p.add_argument("--train", required=True)
    p.add_argument("--check", required=True)
    p.add_argument("--base", default="Qwen/Qwen3-8B", help="an open-weights model whose licence allows your use")
    p.add_argument("-o", "--out", default="adapter")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--qlora", action="store_true", help="load the base in 4 bits")
    p.add_argument("--seed", type=int, default=13)
    p.set_defaults(run=_train)

    p = commands.add_parser("answer", help="get a model's answers to the test set from an OpenAI-compatible API")
    p.add_argument("file")
    p.add_argument("--base-url", required=True, help="such as http://localhost:8000/v1 or https://api.digitspace.ai/v1")
    p.add_argument("--model", required=True)
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--system", help="a file with the system prompt to use instead of the examples' own")
    p.add_argument("--no-key", action="store_true", help="send no API key (a local server)")
    p.add_argument("--extra-body", help='more request fields as JSON, such as \'{"reasoning_effort": "low"}\'')
    p.set_defaults(run=_answer)

    p = commands.add_parser("blind", help="a sheet for people to grade without knowing which model is which")
    p.add_argument("test")
    p.add_argument("a", help="answers from the model in use")
    p.add_argument("b", help="answers from the new model")
    p.add_argument("-o", "--out", default="review.csv")
    p.add_argument("--key", default="review-key.json")
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(run=_blind)

    p = commands.add_parser("compare", help="the four piles, and a report to sign")
    p.add_argument("test")
    p.add_argument("a", help="answers from the model in use")
    p.add_argument("b", help="answers from the new model")
    p.add_argument("--scorer", default="normalised", choices=["exact", "normalised", "contains", "extract", "json"])
    p.add_argument("--pattern", help="for --scorer extract: a regular expression for the part that must match")
    p.add_argument("--fields", help="for --scorer json: comma-separated fields that must match")
    p.add_argument("--grades", help="a graded sheet from `ftk blind`, instead of a scorer")
    p.add_argument("--key", help="the key file from `ftk blind`")
    p.add_argument("--group", help="also count by this field, such as meta.language")
    p.add_argument("--names", help='two names for the report, such as "v1,v2"')
    p.add_argument("-o", "--out", help="write the report (Markdown) here")
    p.set_defaults(run=_compare)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (FormatError, ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
