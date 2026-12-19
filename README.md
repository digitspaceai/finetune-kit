# finetune-kit

From raw examples to a fine-tuned model you've actually tested.

Most of the work in fine-tuning isn't the training run. It's getting the
examples right, keeping the test honest, and knowing whether the new model is
really better. `ftk` does those parts. Why we built it, and what the report
catches, is on our blog: [finetune-kit: test a tuned model before you trust it](https://digitspace.ai/blog/finetune-kit).

![Six steps: ftk check, clean, split, train, answer and compare](assets/pipeline.svg)

| Step        | Command       | What it does                                                                                 |
| ----------- | ------------- | -------------------------------------------------------------------------------------------- |
| 1. Check    | `ftk check`   | Format errors, duplicates, questions with conflicting answers, over-long examples, personal data |
| 2. Clean    | `ftk clean`   | Replaces personal data, drops duplicates and empty examples                                  |
| 3. Split    | `ftk split`   | Test, check and train sets, with no customer or machine on two sides                         |
| 4. Train    | `ftk train`   | A LoRA add-on with TRL and PEFT, stopping when the check set stops improving                 |
| 5. Answer   | `ftk answer`  | Each model's answers to the locked test, from any OpenAI-compatible API                      |
| 6. Compare  | `ftk compare` | The four piles (both right, newly fixed, newly broken, both wrong), and a report to sign     |

Steps 1–3, 5 and 6 need nothing but Python 3.10+. Only training needs
PyTorch and a GPU.

```bash
pip install git+https://github.com/digitspaceai/finetune-kit
pip install "finetune-kit[train] @ git+https://github.com/digitspaceai/finetune-kit"   # to train
```

## Try it in a minute

The [`examples/service-tickets`](examples/service-tickets) folder has 48
made-up service tickets for factory machines, and answers from two pretend
models, so you can run every step except training without a GPU:

```bash
cd examples/service-tickets
ftk check raw.jsonl --label meta.kind
ftk clean raw.jsonl -o clean.jsonl
ftk split clean.jsonl --test 16 --group meta.machine -o splits
ftk compare splits/test.jsonl answers-base.jsonl answers-tuned.jsonl \
    --scorer extract --pattern "R\d+-\d+\.\d+|ASK" --group meta.language \
    --names "Base model,Tuned v1" -o report.md
```

The tuned model gets 3 more right out of 16, and the report shows why that
isn't the end of it: one of its 2 newly broken answers tells an engineer to
restart a machine that smells of burning, where the right answer was to
isolate it and call an electrician. Counting by language shows
the other: it got worse in Malay, which the total hides. See [`sample-report.md`](examples/service-tickets/sample-report.md).

## The data format

One example per line: what was asked and the answer you'd want.

```json
{"id": "t001",
 "prompt": [{"role": "system", "content": "You help field engineers. Name the procedure, then the first step."},
            {"role": "user", "content": "E17 on packer 4, serial PK-2208, stops after 10 min"}],
 "completion": [{"role": "assistant", "content": "Procedure R4-3.2. Servo overload. Check the belt tension first."}],
 "meta": {"machine": "PK-2208", "language": "en"}}
```

`{"messages": [...]}` files (the answer is the last assistant message) and
plain `{"prompt": "...", "completion": "..."}` work too. Anything else on the
line, such as `meta`, is kept, and can be used to group the split or the
results.

## The steps

### 1. Check

```bash
ftk check data.jsonl --label meta.category
```

Errors (exit code 1): lines that aren't JSON or aren't examples, empty
answers, unknown roles, repeated ids. Warnings: exact duplicates, the same
question with different answers (settle which is right before training),
examples longer than `--max-tokens`, personal data, and groups with fewer
than 50 examples.

### 2. Clean

```bash
ftk clean data.jsonl -o clean.jsonl --names staff-names.txt
```

Replaces email addresses, phone numbers, card numbers (Luhn-checked), IP
addresses and ID numbers (Singapore NRIC/FIN, Malaysian MyKad, Indonesian NIK,
Thai ID) with `[EMAIL]`, `[PHONE]` and so on. It errs towards removing too
much. **Names can't be found by patterns**: pass a list with `--names`, use a
named-entity tool, or have a person read the data. A tuned model can repeat
what it saw.

### 3. Split

```bash
ftk split clean.jsonl --test 200 --check 0.1 --group meta.customer -o splits
```

- **test**: 100 to 300 cases, locked away, used only to decide between versions.
- **check**: about a tenth of the rest, watched during training to know when to stop.
- **train**: everything else.

`--group` keeps every example of one customer, machine or month on the same
side, so near-copies can't leak into the test. Without it, identical
questions are kept together. The same seed gives the same split.

### 4. Train

```bash
ftk train --train splits/train.jsonl --check splits/check.jsonl \
    --base Qwen/Qwen3-8B --rank 16 --lr 1e-4 --epochs 3 -o fault-codes-v1
```

LoRA trains a small add-on instead of the whole model, so the base stays as
it is. The check set is scored after each epoch; training stops when it stops
improving, and the best epoch is kept. `--qlora` loads the base in 4 bits to
fit a larger model on a smaller GPU (`pip install "finetune-kit[qlora]"`).

Choose a base with open weights and a licence that allows your use, and test
two or three untuned first.

### 5. Answer

Serve the base with your add-on (for example with
[vLLM](https://docs.vllm.ai)), then ask both models the locked test:

```bash
vllm serve Qwen/Qwen3-8B --enable-lora --lora-modules fault-codes=./fault-codes-v1

ftk answer splits/test.jsonl --base-url http://localhost:8000/v1 --no-key \
    --model fault-codes -o answers-new.jsonl
ftk answer splits/test.jsonl --base-url https://api.digitspace.ai/v1 \
    --model auto -o answers-old.jsonl          # key from DIGITSPACE_API_KEY
```

Any OpenAI-compatible API works. The key is read from `FTK_API_KEY`,
`DIGITSPACE_API_KEY` or `OPENAI_API_KEY`. Answers are written as they arrive;
run the same command again to fill in any that failed. `--extra-body` adds request
fields, such as `'{"reasoning_effort": "low"}'` for a reasoning model.

### 6. Compare

```bash
ftk compare splits/test.jsonl answers-old.jsonl answers-new.jsonl \
    --scorer extract --pattern "R\d+-\d+\.\d+|ASK" --group meta.language -o report.md
```

| Scorer       | Right when                                                     |
| ------------ | -------------------------------------------------------------- |
| `exact`      | The answer is the expected text                                |
| `normalised` | The same, ignoring case, spacing and end punctuation (default) |
| `contains`   | The expected text appears in the answer                        |
| `extract`    | The first match of `--pattern` is the same in both             |
| `json`       | The answer is JSON and `--fields` (or every field) match       |

When people judge the answers, grade them blind: `ftk blind` writes a sheet
with the two answers in random order and the key in a separate file. Fill in
yes or no, then `ftk compare ... --grades review.csv --key review-key.json`.

The report gives the totals, the four piles, an exact McNemar test on the
cases that changed (could the difference be luck?), results by group, every
newly broken case in full, and a place to sign. **A higher total can hide a
dangerous mistake: read every newly broken case before anyone approves.**

![240 tickets as dots: 211 both right, 18 newly fixed, 3 newly broken, 8 both wrong. The tuned model scores 15 higher, but if one of the 3 broken answers names the wrong isolation step, it isn't released.](assets/four-piles.svg)

## The method

This kit follows DigitSpace's guides:

- [How to fine-tune a model, step by step](https://digitspace.ai/learn/how-to-fine-tune)
- [Preparing data for fine-tuning](https://digitspace.ai/learn/fine-tuning-data)
- [LoRA, QLoRA or full fine-tuning?](https://digitspace.ai/learn/lora-vs-full-fine-tuning)
- [Is the tuned model really better?](https://digitspace.ai/learn/test-a-fine-tuned-model)

If you'd rather have it done for you, on your data and your hardware, see
[SuperModel](https://digitspace.ai/products/super-model) or write to
hello@digitspace.ai.

## License

[Apache 2.0](LICENSE).
