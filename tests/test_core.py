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


def _digest_divergence_case(index: int, *, cause: str) -> Case:
    anomaly = Anomaly(
        observation=Observation(f"run {index} produced a divergent digest"),
        baseline="sealed result must be bit-for-bit identical",
        deviation="digest differs by run",
    )
    case = Case(anomaly)
    rival = Hypothesis(f"rival-{index}", explains=anomaly.deviation)
    rival.predict("unrelated cause would not reproduce under reordering", lambda: False)
    case.rival(rival)

    h = Hypothesis(f"{cause}-{index}", explains=anomaly.deviation)
    h.predict("digest changes under reordering", lambda: True)
    case.conclude(h)
    return case


def _explained_by_float(case: Case) -> bool:
    return case.conclusion is not None and case.conclusion.name.startswith("float-")


def test_law_requires_a_concluded_case():
    anomaly = Anomaly(observation=Observation("x"), baseline="y", deviation="z")
    case = Case(anomaly)
    law = Law("floats-cause-digest-drift", statement="...", predicate=_explained_by_float)
    with pytest.raises(RefusalError):
        law.test(case)


def test_law_accumulates_support_across_independent_cases():
    law = Law("floats-cause-digest-drift", statement="...", predicate=_explained_by_float)

    for i in range(3):
        case = _digest_divergence_case(i, cause="float")
        law.absorb(case)

    assert law.support == 3
    assert law.status == "holding"
    assert not law.falsified


def test_law_is_falsified_by_a_genuine_counterexample():
    law = Law("floats-cause-digest-drift", statement="...", predicate=_explained_by_float)
    law.absorb(_digest_divergence_case(0, cause="float"))
    law.absorb(_digest_divergence_case(1, cause="float"))

    # a third case shows the same symptom but a different concluded cause
    counterexample = _digest_divergence_case(2, cause="clock-skew")
    verdict = law.test(counterexample)

    assert verdict is Verdict.REFUTED
    assert law.falsified
    assert law.status == "falsified"
    assert law.counterexamples == [counterexample]
    assert law.support == 2  # the two real supporting cases are not erased


def test_falsified_law_refuses_further_testing():
    law = Law("floats-cause-digest-drift", statement="...", predicate=_explained_by_float)
    law.test(_digest_divergence_case(0, cause="clock-skew"))
    assert law.falsified

    with pytest.raises(RefusalError):
        law.test(_digest_divergence_case(1, cause="float"))


def test_attempt_refutation_stops_at_the_first_counterexample():
    law = Law("floats-cause-digest-drift", statement="...", predicate=_explained_by_float)
    candidates = [
        _digest_divergence_case(0, cause="float"),
        _digest_divergence_case(1, cause="clock-skew"),
        _digest_divergence_case(2, cause="float"),
    ]

    verdict = law.attempt_refutation(candidates)

    assert verdict is Verdict.REFUTED
    assert law.support == 1  # only case 0 was absorbed before the break
    assert len(law.counterexamples) == 1  # case 2 was never reached
