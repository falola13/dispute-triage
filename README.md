# dispute-triage

An LLM classifier for payment disputes, and — the actual point — the evaluation
harness that decides whether its output is good enough to act on.

Calling a model is the easy half. This is about the other half: a labelled set,
per-class precision and recall, versioned prompts scored against each other,
and a regression gate that fails CI when quality drops.

## Results

All three scored on the same 90 cases. Claude Haiku 4.5 on Bedrock,
temperature 0.

| Classifier | Accuracy | Macro F1 | Unparseable | Off-format |
|---|---|---|---|---|
| keyword baseline | 0.400 | 0.440 | 0 | — |
| Haiku, prompt v1 | 0.911 | 0.918 | 6 | **90 / 90** |
| Haiku, prompt v2 | **1.000** | **1.000** | 0 | 0 |

**A perfect score is a statement about the dataset, not the system.** v2 solving
all 90 means this benchmark is saturated for this model: it can no longer
distinguish a good prompt from a better one, and any further "improvement"
would be unmeasurable. The correct response is harder cases, not a victory lap.
That is the honest read and it is why the number is presented with this
caveat attached rather than as a headline.

What the comparison *does* legitimately show:

```
$ python -m dispute_triage.cli --compare results/bedrock-haiku-v1.json \
                                         results/bedrock-haiku-v2.json
v1     macro F1 0.918
v2     macro F1 1.000
delta           +0.082

8 case(s) changed:
  d036  item_not_received  ->  not_as_described
  d079  None  ->  other
  d080  not_as_described  ->  other
  d081  None  ->  other
  ...
```

Six of the eight were `None` under v1 — the model answering unparseably rather
than wrongly. Nearly all of them are `other`, the category that requires
deciding something is *not* one of the specific ones. Prompt v2 spells out that
boundary explicitly and the failures disappear. That is a real, located
finding: the aggregate moved 0.082, and the diff says exactly which cases and
why.

### The format problem, which the accuracy number hides

Prompt v1 scores 0.918 and is still unusable. Every single one of its 90
responses violated the output format:

```
**item_not_received**

The customer paid for headphones, has
```

Correct answer, wrapped in markdown, followed by an explanation the token cap
truncated mid-sentence. It parses — the harness takes the first line and strips
emphasis — but a prompt whose output is 100% off-format is one small change
away from output the parser cannot recover, and the accuracy figure alone would
never tell you. v2's instruction to reply with the category and nothing else
takes that from 90/90 violations to 0.

This is the reason `off-format` is tracked separately from correctness. "Right
answer, wrong shape" and "wrong answer" are different problems with different
fixes.

### What the keyword baseline is for

```
class                      n    prec     rec      f1
item_not_received         18   1.000   0.278   0.435
not_as_described          18   0.833   0.278   0.417
unauthorised              15   1.000   0.267   0.421
duplicate_charge          12   1.000   0.583   0.737
refund_not_processed      15   0.750   0.200   0.316
other                     12   0.188   1.000   0.316
```

High precision, low recall almost everywhere, with `other` inverted — recall
1.000, precision 0.188. A bag of keywords matching give-away phrases and
dumping everything else into `other`. 0.440 is the bar the model had to clear,
and it is why 0.918 for a terse prompt is worth something rather than being an
unanchored number.

## Why a keyword baseline exists at all

Two reasons, and the second is the one that keeps paying:

1. **It sets the bar.** Every LLM result should have to answer "is this beating
   a stupid approach?"
2. **It runs in CI for free.** No credentials, no network, no cost — so the
   harness, the metrics, and the regression gate are exercised on every push.
   The model is the part you cannot afford to run on every commit; the
   machinery around it is the part you cannot afford to leave untested.

## The dataset

90 hand-written cases across six categories, in
`dispute_triage/data/disputes.jsonl`. Minimum 10 per class, because per-class
precision on three examples is noise rather than evidence — `test_dataset.py`
enforces that.

They are hand-written rather than generated, and that is a deliberate cost.
Templated data would have been quicker and would have scored near-perfectly,
which is precisely the problem: an eval set that everything passes measures
nothing. Around a fifth of the cases are marked `hard:` and were written to be
genuinely ambiguous:

- *"I would like my money back please, the item never arrived."* — refund
  language, but the cause is non-delivery
- *"Ordered a size 42, they sent a 38, and now they want me to pay return
  shipping."* — two complaints, one is the dispute
- *"My son used my card without asking."* — unauthorised by the cardholder,
  but not fraud in the usual sense
- *"The item arrived exactly as described but I've changed my mind."* — nothing
  is wrong; this is `other`

A test asserts those hard cases stay present, so the set cannot quietly drift
toward being easy.

**Limitations, stated plainly.** 90 cases is small. They are synthetic, written
by one person, in one register of English, and labelled by that same person —
so they encode one reading of the category boundaries. Real dispute text is
messier, multilingual, and often contains several complaints at once. These
numbers are a development signal, not a production estimate.

And the set is now **saturated**: prompt v2 gets all 90, so it cannot measure
any further improvement. The next useful work on this project is not a better
prompt — it is harder cases. Multi-complaint disputes, non-native phrasing,
deliberate misdirection, and the boundary between `unauthorised` and
buyer's-remorse are all places this set is currently too generous.

## Design decisions worth defending

**Metrics are implemented, not imported.** scikit-learn would do this in three
lines. Writing it out makes the decisions visible, and the decisions are where
the meaning is:

- **Macro F1 is the headline**, not accuracy or micro F1. The rare classes are
  the expensive ones to get wrong; micro-averaging lets a model look strong by
  nailing the majority class and failing everything else.
- **Precision for a class the model never predicted is 0.0, not 1.0.** The 0/0
  case is undefined and the optimistic reading awards credit for a class never
  attempted.
- **Off-schema answers count as wrong and are never dropped.** Silently
  discarding them would let a model that answers correctly half the time and
  rambles the rest report 100% accuracy.
- **Failed calls are excluded from scoring but reported loudly.** A throttled
  request is not a model mistake, and averaging it in would make an
  infrastructure problem look like a worse prompt. A run with any failures
  refuses to be saved as a baseline.

**Strict label parsing.** Models like to answer *"This is an
item_not_received case"*. Accepting a substring would rescue sloppy output and
inflate the score, so only an exact token is accepted after normalisation.

**Temperature 0 and a 16-token cap.** Sampling variety is pure downside for
classification and makes runs irreproducible. The tiny cap turns "ignored the
instruction and wrote an essay" into a visible parse failure rather than a
larger bill.

## Two failures that shaped the code

Both are in the repo because they are the interesting part.

**A throttled run threw away eighty completed classifications.** The first full
sweep raised `ThrottlingException` after boto3's retries, which propagated out
of the thread pool and killed everything — no partial results, nothing to
inspect. Now each case is attempted independently, a failure is recorded
against that case, and a partial run still produces a readable and visibly
incomplete report. The client also uses adaptive retry mode, which rate-limits
client-side instead of retrying into the same wall, and the default concurrency
dropped from 4 to 2.

**Bedrock throttles harder than boto3's retries handle.** Even at one worker,
two or three calls in a 90-case sweep still failed after adaptive retry — and
because a run with any failures refuses to be saved, that blocked the whole
thing. There is now a second pass that re-runs only the failed cases, serially,
with growing pauses (2s, 5s, 15s). It costs nothing when the first pass is
clean, and it took the sweep from 6 errors to 0.

**Cheap per call is not cheap per afternoon.** Evaluations are paid-API loops
and the bill arrives after the experimenting. Runs now estimate their cost up
front and refuse to exceed `--max-spend` (default $0.25) without `--yes`:

```
$ python -m dispute_triage.cli --classifier bedrock --max-spend 0.01
estimated: 90 calls, ~33,300 input tokens, ~$0.03

refusing to spend ~$0.03 (limit $0.01).
Pass --yes to proceed, --max-spend to raise the limit, or --limit N to score fewer cases.
```

Unknown models fall back to the *dearer* rate, since "unknown" must not mean
"free". There is a test for that.

## Running it

```bash
pip install -e ".[dev]"      # harness and tests, no AWS needed
pip install -e ".[bedrock]"  # adds boto3, for real model runs

python -m dispute_triage.cli                      # keyword baseline
python -m dispute_triage.cli --classifier bedrock --prompt v2
python -m dispute_triage.cli --compare results/a.json results/b.json
pytest
```

`--compare` diffs two saved runs and names the cases that moved, which is the
only view that makes a prompt change reviewable. A macro F1 that holds steady
can still hide two classes swapping failures.

Bedrock needs AWS credentials with `bedrock:InvokeModel`, and a **cross-region
inference profile id** — the `us.` prefix. Current Claude models reject
on-demand invocation by bare model id, and the error names the constraint
without naming the fix.

## Layout

```
dispute_triage/
├── schema.py         Label, Dispute, Prediction
├── dataset.py        loading with validation that fails loudly
├── metrics.py        precision/recall/F1/confusion, hand-implemented
├── evaluate.py       run a classifier, score it, persist the full run
├── cost.py           spend estimation and the guard
├── cli.py            entry point
├── classifiers/
│   ├── keyword.py    deterministic baseline; what CI scores
│   └── bedrock.py    Claude on Bedrock
├── prompts/          v1 (terse) and v2 (explicit boundaries)
└── data/             90 labelled disputes
tests/                29 tests: metrics, dataset integrity, resilience, regression
```
