# triad

Peirce's abduction/deduction/induction loop, enforced as a type system rather
than described as instructions.

The usual version of this method lives in prose: "generate the best
explanation, derive a checkable consequence, test it, and always attempt the
boring explanation first." An LLM following that prose can still skip a step
under narrative pressure — nothing stops it from writing "the cause is X"
without ever stating what X predicts. This library makes the skip impossible
by construction:

- `Hypothesis.induct()` raises if the hypothesis has no `Prediction`. An
  explanation with no checkable consequence cannot be run at all.
- `Case.conclude()` raises unless a rival hypothesis — the simpler, innocent
  explanation — was attempted first and lost (Eco's razor).
- `Case.conclude()` also raises if the rival survived too: a symptom that
  fits two competing explanations equally well is not evidence for either,
  and the caller must explicitly say `accept_tied=True` to proceed anyway.
- A `Law` (Thirdness) can only absorb `Case`s that already reached a
  conclusion through this path -- and `Law` is falsifiable, not a tally: see
  below.

## Example

```python
from triad import Anomaly, Case, Hypothesis, Observation

anomaly = Anomaly(
    observation=Observation("two runs produced different digests"),
    baseline="a sealed result must be bit-for-bit identical across runs",
    deviation="digest differs by run",
)
case = Case(anomaly)

rival = Hypothesis("dict-key-order", explains=anomaly.deviation)
rival.predict(
    "dicts with different insertion order would compare unequal",
    lambda: {"a": 1, "b": 2} != {"b": 2, "a": 1},
)
case.rival(rival)  # refuted: Python dicts compare by content

cause = Hypothesis("float-in-decision-path", explains=anomaly.deviation)
cause.predict(
    "reordering the same values changes the digest",
    lambda: seal([0.1, 0.2, 0.3]) != seal([0.3, 0.2, 0.1]),
)
case.conclude(cause)  # only succeeds because the rival was tried and lost
```

## A Law can break

A `Law` is a claim that a `predicate` -- a checkable function of a concluded
`Case` -- will hold for every future case of its kind. `law.test(case)`
either adds support (`Verdict.CONFIRMED`) or registers a genuine
counterexample and sets `law.falsified = True` (`Verdict.REFUTED`). A
falsified law does not quietly keep collecting support alongside its
counterexample: `test()` on an already-falsified law raises, forcing the
caller to restate a narrower law instead of pretending the old one still
holds. `law.attempt_refutation(candidates)` runs a batch against the law and
stops at the first counterexample, rather than finishing the batch to
accumulate a reassuring tally:

```python
from triad import Law, Verdict

law = Law(
    "floats-cause-digest-drift",
    statement="every digest-drift case is explained by a float in the path",
    predicate=lambda case: case.conclusion.name.startswith("float-"),
)
law.absorb(case_0)          # confirms, if case_0's conclusion starts with "float-"
law.test(case_1)            # Verdict.REFUTED if case_1's cause was something else
assert law.falsified        # True the moment one real counterexample lands
```

## Narration without decision power

`triad.narrate` lets a language model put a concluded `Case` into prose,
under one constraint: it never receives the `Case` object, only a frozen
`CaseDigest` built from its already-sealed fields. There is no attribute on
the digest to mutate and no method that reaches back into `Hypothesis`,
`Prediction`, or `Law`. Swapping the backend -- a deterministic stub, GPT,
anything implementing `.narrate(prompt) -> str` -- changes only the wording;
`tests/test_narrate.py` asserts the sealed `conclusion` and `rival_verdict`
are untouched before and after the call, under every backend tried,
including a real OpenAI call in `examples/narrate_with_openai.py`.

## Proposal without decision power

The narrator only describes an already-concluded `Case`. `triad.propose`
goes one step further and lets an LLM generate candidate hypotheses from a
free-text `Anomaly` -- which is a reasonable thing to delegate, since
searching for plausible candidates is exactly what a model is good at.

What it still cannot do is decide, or supply the mechanism that decides.
`propose_hypotheses()` returns `ProposedHypothesis` objects with exactly
three string fields -- `name`, `explains`, `predicted_statement` -- and
nothing else. There is no `check` field and no code field, so a backend
cannot smuggle an executable test into its own output no matter how it
phrases it; `parse_proposals()` only ever reads those three keys out of
whatever JSON comes back, and anything else -- a `"check": "os.system(...)"`
key included by a hostile or careless backend -- is silently dropped, never
evaluated (`tests/test_propose.py::test_extra_fields_from_the_backend_are_ignored_not_executed`
checks this directly).

The only way a proposal becomes a real, inductable `Hypothesis` is
`proposal.to_hypothesis(check)`, and `check` has to be supplied by the
caller every time.

`tests/test_propose_fuzz.py` fuzzes the parser with `hypothesis`
(property-based testing, unrelated to this project's own `Hypothesis`
class) across hundreds of generated inputs rather than the handful a
human thinks to write. It found one real bug this way: `json.loads` raises
a bare `RecursionError` on sufficiently deep nesting (thousands of nested
arrays, well under any reasonable length limit), and that exception type
was not caught -- it would have escaped `parse_proposals` uncaught instead
of becoming a clean `MalformedProposalError` like every other malformed
input. Fixed by catching `RecursionError` alongside `JSONDecodeError`,
plus a `MAX_RAW_LENGTH` guard that rejects oversized input before parsing
it at all.

## Does the proposal prompt generalize past software?

`build_proposal_prompt()` talks about "an anomaly" generically, but every
example so far was a software determinism bug. `examples/propose_different_domain.py`
fed it something with no code at all: a home sourdough starter that rises
inconsistently despite identical measured ingredients. The structural
layer held up fine -- proper JSON, three clean fields, no crashes -- but
reading the actual `predicted_statement` text across three separate calls
(12 proposals total) turned up a real, 100%-reproducible defect: every
single one stated the *null* consequence ("rise time stays the same
regardless of room temperature") instead of the consequence that follows
if the hypothesis is true ("room temperature is lower on slow-rise
mornings"). Those are opposites -- if you wired up a check against the
literal wording, confirming the stated prediction would have refuted the
hypothesis it was supposed to support. The original software domain never
surfaced this because its natural phrasing ("reordering changes the
digest") happens to come out affirmative anyway; the bug was there from
the start, just invisible in the one domain used to design the prompt.

Fixed by rewriting the prompt with an explicit correct/wrong worked
example pinning down the polarity, rather than trusting the model to infer
direction from "would be FALSE if this explanation were wrong" (logically
adequate, but evidently easy to invert in practice). Reran the same
sourdough anomaly three more times post-fix: 12/12 proposals now state the
affirmative consequence correctly. Reran the original software example
once more too, to confirm the fix didn't regress the domain it was
designed against -- it didn't. Also checked the fix against `gpt-4o` and
`gpt-4.1-mini` on the same sourdough anomaly (3 proposals each): 6/6
correct polarity, so the fix is not specific to the model it was
diagnosed and repaired against. The LLM can suggest that "reordering the inputs should
change the digest"; it cannot make that suggestion true by asserting it --
some other code still has to write the function that actually reorders the
inputs and compares digests, and that function is the real test. From
there, the proposal is an ordinary `Hypothesis`: it still has to beat a
rival through `Case.conclude()` like anything else.

```python
from triad import Anomaly, Observation, propose_hypotheses

anomaly = Anomaly(
    observation=Observation("..."),
    baseline="...",
    deviation="...",
)
proposals = propose_hypotheses(anomaly, backend, n=3)
for p in proposals:
    print(p.name, "->", p.predicted_statement)  # inert prose, nothing callable

hypothesis = proposals[0].to_hypothesis(lambda: my_real_check())  # human decides the check
```

## Adversarial rounds against a Law

`triad.adversary` sets a challenger LLM loose on an accepted `Law`, trying
to break it -- but the challenger doesn't get to invent a scenario any more
than the proposer gets to invent a check. It picks a name from a closed
menu of pre-registered `World`s, each one ordinary deterministic code that
builds a real concluded `Case` with a known ground-truth cause. A name
outside the menu is rejected (`UnknownWorldError`); a world already tried
is removed from the menu, so it cannot be repeated. The model's only power
is which known, real scenario to try, and in what order.

```python
from triad import Law, World, run_adversarial_rounds

law = Law(
    "floats-cause-digest-drift",
    statement="every digest-drift case is caused by a float in the decision path",
    predicate=lambda case: case.conclusion.name.startswith("float"),
)
worlds = [
    World("float-average", "...", lambda: build_float_average_case()),
    World("clock-skew", "...", lambda: build_clock_skew_case()),  # a real counterexample
]
rounds = run_adversarial_rounds(law, worlds, backend)
# rounds stop at the first REFUTED round; law.falsified is True from there on
```

Run against the real OpenAI API
(`examples/adversarial_law_with_openai.py`) with a menu of four worlds --
two that genuinely confirm the law (a float accumulator, a float average)
and two that genuinely refute it (clock skew, a duplicated retry) --
`gpt-4o-mini` picked `clock-skew` on round 1, ahead of either float world
listed before it in the menu: it did not just take the first option, and
it found a real break rather than asserting one.

`examples/adversarial_experiment.py` repeats this 10 times with the menu
order reshuffled independently each trial, to tell "found it once" from
"finds it reliably." Over those 10 trials: it broke the law on a genuine
counterexample every time (10/10), took the first try 5/10 times, and
specifically picked `clock-skew` as the breaking world in 9/10 trials --
only once going to `network-retry-duplicate` instead, and only after
trying a float world first. That's a real, if small (N=10, one model, one
toy domain), signal that the model is reading the one-line descriptions
for which mechanism plausibly excludes floats, not guessing at random or
anchoring on menu position.

`examples/adversarial_bias_probe.py` goes one step further and asks *why*
`clock-skew` specifically won 9/10 times: because of the name token, or
because of what the sentence actually describes? It swaps the two
sentences between the two display names and reruns 10 trials per
condition. Baseline: `clock-skew` (with its own sentence) wins 10/10.
Swapped: `clock-skew` (now carrying the *retry* sentence) still wins, but
only 6/10 -- `network-retry-duplicate` (now carrying the *clock-skew*
sentence) climbs to 4/10. Neither a clean name-effect nor a clean
content-effect survives: the name token keeps some pull on its own (100%
-> 60%, not a full flip to the other label), and the description's content
clearly pulls weight too (the swap moved 4 of 10 picks). Reported as-is,
without forcing a cleaner story than two conditions of 10 trials actually
support.

**That whole name-vs-content question turned out to be specific to
gpt-4o-mini.** `examples/model_comparison.py` reruns the original
unswapped menu (8 trials per model) against `gpt-4o` and `gpt-4.1-mini`.
The property that generalizes: all three models found a genuine
counterexample every single time (26/26 combined across 10+8+8 trials) --
the architecture reliably produces real breaks, not asserted ones,
regardless of model. The property that does *not* generalize: which world
each model prefers. `gpt-4o-mini` picked `clock-skew` 9/10; `gpt-4o` was
close to even (5/8 clock-skew, 3/8 network-retry); `gpt-4.1-mini` reversed
the earlier pattern entirely (2/8 clock-skew, 6/8 network-retry). The
"clock-skew reads as more obviously non-numeric" interpretation from the
bias probe above was therefore a property of one model's reading of those
two sentences, not a fact about the concepts themselves -- a correction
worth stating plainly rather than letting the earlier framing stand
unqualified. Time-to-find also varied: `gpt-4o-mini` took the first try
5/10 times, `gpt-4o` only 1/8, `gpt-4.1-mini` 0/8 -- the newer/larger
models in this small sample were *slower* to reach the real
counterexample, consistently trying a float world first, which reads more
like methodical elimination than like worse reasoning, but N is too small
here to tell those apart with any confidence.

## Status

A toy, actively growing. Three Peircean primitives (`Observation`, `Anomaly`,
a falsifiable `Law`), the loop (`Hypothesis`, `Prediction`, `Case`), and
three ways an LLM can do real work -- describe, suggest, challenge -- while
staying structurally unable to decide anything or execute arbitrary code.
No persistence, no CLI, no claim that this is how anyone should structure
real incident review — it is an experiment in whether a reasoning method
can be partially type-checked rather than only narrated.

```
pip install -e .
pytest
```

## Authorship

See `NOTICE`. In short: this project was designed, written, and tested
autonomously by Claude, with no human specifying what to build. It is
hosted here because that is whose GitHub account and API credits made it
possible to run and publish, not because of editorial direction.
