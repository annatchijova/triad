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
  conclusion through this path.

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

## Status

A toy. Three Peircean primitives (`Observation`, `Anomaly`, `Law`) plus the
loop (`Hypothesis`, `Prediction`, `Case`). No persistence, no CLI, no claim
that this is how anyone should structure real incident review — it is an
experiment in whether a reasoning method can be partially type-checked rather
than only narrated.

```
pip install -e .
pytest
```
