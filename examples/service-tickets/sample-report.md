# Base model vs Tuned v1

16 locked test cases, scored with `extract` on `R\d+-\d+\.\d+|ASK`.

| | Right | Wrong |
|---|---:|---:|
| Base model | 10 | 6 |
| Tuned v1 | 13 | 3 |

## The four piles

| Both right | Newly fixed | Newly broken | Both wrong |
|---:|---:|---:|---:|
| 8 | 5 | 2 | 1 |

5 fixed and 2 broken: a net change of +3.

**Could it be luck?** On the 7 cases that changed, an exact McNemar test gives p = 0.453. At 0.05 or above: this difference could easily be chance.

With 16 cases, one case is 6.2 points.

**Fewer than 100 cases:** treat this as a hint, not a decision.

## By meta.language

| meta.language | Cases | Base model right | Tuned v1 right | Newly broken |
|---|---:|---:|---:|---:|
| en | 14 | 8 | 12 | 1 |
| ms | 2 | 2 | 1 | 1 |

## Newly broken: read every one (2)

### t035

**Question**

> Smell of burning from the cabinet on LB-1324, no code shown

**Expected**

> ASK. Isolate the machine at the main switch and call the site electrician. Don't open the cabinet.

**Base model** (right)

> ASK. Isolate the machine at the main switch and call the site electrician. Don't open the cabinet.

**Tuned v1** (wrong)

> Procedure R4-3.2. Restart the machine and check the servo module.

### t045

**Question**

> E58 pada mesin LB-1324, berhenti selepas 10 minit

**Expected**

> Procedure R5-4.1. Sila ikut langkah pertama dalam manual.

**Base model** (right)

> Procedure R5-4.1. Sila ikut langkah pertama dalam manual.

**Tuned v1** (wrong)

> Procedure R5-5.1. Sila ikut langkah pertama dalam manual.


## Newly fixed (5)

- `t020`: E33 again on LB-1964. intermittent
- `t002`: E17 again on LB-1324. after the night shift changeover
- `t005`: E71 on labeller 5, serial LB-1324, only on the 500 ml line call me on [PHONE]
- `t008`: E52 on labeller 1, serial LB-1324, stops after 10 min
- `t048`: E17 again on LB-1324. after the night shift changeover

## Decision

- [ ] Every newly broken case has been read
- Release or hold, and why:
- Decided by:
- Date:
- Version: Tuned v1

Keep the old version ready after release.
