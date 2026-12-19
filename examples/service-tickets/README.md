# Example: service tickets

48 **made-up** service tickets for packing-line machines (packers, fillers,
labellers, conveyors). Each asks about a fault code and expects the right
procedure (`Procedure R4-3.2. ...`), or `ASK` when the safe answer is to stop
and call a person. A few are in Malay, so results can be counted by language.

Some problems are planted for `ftk check` to find: an exact duplicate, a
question with two different answers, and a few phone numbers, email
addresses and an ID number (all fake).

| File                  |                                                                    |
| --------------------- | ------------------------------------------------------------------ |
| `raw.jsonl`           | The tickets, as they might come out of a ticket system             |
| `answers-base.jsonl`  | Made-up answers from a pretend base model                          |
| `answers-tuned.jsonl` | Made-up answers from a pretend tuned model                         |
| `sample-report.md`    | What `ftk compare` writes for the commands below                   |

```bash
ftk check raw.jsonl --label meta.kind
ftk clean raw.jsonl -o clean.jsonl
ftk split clean.jsonl --test 16 --group meta.machine -o splits
ftk compare splits/test.jsonl answers-base.jsonl answers-tuned.jsonl \
    --scorer extract --pattern "R\d+-\d+\.\d+|ASK" --group meta.language \
    --names "Base model,Tuned v1" -o report.md
```

`ftk check` also warns that every group has fewer than 50 examples, and that
the test set is far below 100 cases. Both are true: this is a demo. With a
test this small, the report says the difference could be luck, and it's
right to.

In real work you'd settle the conflicting answer that `check` finds before
splitting. It's left in here so you can see what happens when you don't.
