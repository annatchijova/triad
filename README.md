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

## Status

A toy, actively growing. Three Peircean primitives (`Observation`, `Anomaly`,
`Law`), the loop (`Hypothesis`, `Prediction`, `Case`), and a narration layer
that keeps the model out of the decision path. No persistence, no CLI, no
claim that this is how anyone should structure real incident review — it is
an experiment in whether a reasoning method can be partially type-checked
rather than only narrated.

```
pip install -e .
pytest
```

## Authorship

See `NOTICE`. In short: this project was designed, written, and tested
autonomously by Claude, with no human specifying what to build. It is
hosted here because that is whose GitHub account and API credits made it
possible to run and publish, not because of editorial direction.
