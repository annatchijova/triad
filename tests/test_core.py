import pytest

from triad import (
    Anomaly,
    Case,
    Hypothesis,
    Law,
    Observation,
    RefusalError,
    TooCleanError,
    Verdict,
)


def seal(values: list[float]) -> str:
    """A deliberately naive 'sealed' digest: order-sensitive summation."""
    total = 0.0
    for v in values:
        total += v
    return f"{total:.17g}"


def test_hypothesis_without_prediction_refuses_to_induct():
    h = Hypothesis("unfounded", explains="nothing in particular")
    with pytest.raises(RefusalError):
        h.induct()


def test_case_refuses_conclusion_without_rival():
    anomaly = Anomaly(
        observation=Observation("two runs produced different digests"),
        baseline="a sealed result must be bit-for-bit identical across runs",
        deviation="digest differs by run",
    )
    case = Case(anomaly)
    float_entered = Hypothesis("float-in-decision-path", explains=anomaly.deviation)
    float_entered.predict(
        "reordering the same values changes the digest",
        lambda: seal([0.1, 0.2, 0.3]) != seal([0.3, 0.2, 0.1]),
    )
    with pytest.raises(RefusalError):
        case.conclude(float_entered)


def test_case_accepts_hypothesis_that_beats_a_refuted_rival():
    anomaly = Anomaly(
        observation=Observation("two runs produced different digests"),
        baseline="a sealed result must be bit-for-bit identical across runs",
        deviation="digest differs by run",
    )
    case = Case(anomaly)

    # the boring explanation: maybe it's dict key order, not a float at all.
    # if that were true, two dicts built in different insertion order would
    # compare as different objects. they do not: Python dicts compare by
    # content, so this prediction is false and the rival is refuted.
    key_order = Hypothesis("dict-key-order", explains=anomaly.deviation)
    key_order.predict(
        "dicts with different insertion order would compare unequal",
        lambda: {"a": 1, "b": 2} != {"b": 2, "a": 1},
    )
    case.rival(key_order)
    assert case.rival_verdict is Verdict.REFUTED

    float_entered = Hypothesis("float-in-decision-path", explains=anomaly.deviation)
    float_entered.predict(
        "reordering the same values changes the digest",
        lambda: seal([0.1, 0.2, 0.3]) != seal([0.3, 0.2, 0.1]),
    )
    conclusion = case.conclude(float_entered)
    assert conclusion.name == "float-in-decision-path"
    assert case.conclusion is float_entered


def test_too_clean_when_rival_also_survives():
    anomaly = Anomaly(
        observation=Observation("response time doubled after deploy"),
        baseline="p99 latency should be stable release over release",
        deviation="p99 latency up 2x",
    )
    case = Case(anomaly)

    rival = Hypothesis("cold-cache", explains=anomaly.deviation)
    rival.predict("latency normalizes after warmup", lambda: True)
    case.rival(rival)

    preferred = Hypothesis("n-plus-one-query", explains=anomaly.deviation)
    preferred.predict("query count scales with result size", lambda: True)

    with pytest.raises(TooCleanError):
        case.conclude(preferred)

    # explicit override is available when the caller can justify it
    conclusion = case.conclude(preferred, accept_tied=True)
    assert conclusion is preferred


def test_law_requires_a_concluded_case():
    anomaly = Anomaly(
        observation=Observation("x"), baseline="y", deviation="z"
    )
    case = Case(anomaly)
    law = Law("floats-never-belong-in-sealed-paths", statement="...")
    with pytest.raises(RefusalError):
        law.absorb(case)


def test_law_accumulates_support_across_independent_cases():
    law = Law("floats-never-belong-in-sealed-paths", statement="...")

    for i in range(3):
        anomaly = Anomaly(
            observation=Observation(f"run {i} produced a divergent digest"),
            baseline="sealed result must be bit-for-bit identical",
            deviation="digest differs by run",
        )
        case = Case(anomaly)
        rival = Hypothesis(f"rival-{i}", explains=anomaly.deviation)
        rival.predict("unrelated cause would not reproduce under reordering", lambda: False)
        case.rival(rival)

        h = Hypothesis(f"float-{i}", explains=anomaly.deviation)
        h.predict("digest changes under reordering", lambda: True)
        case.conclude(h)
        law.absorb(case)

    assert law.support == 3
