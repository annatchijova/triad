import pytest

from triad import (
    Anomaly,
    Case,
    Hypothesis,
    Law,
    Observation,
    UnknownWorldError,
    Verdict,
    World,
    run_adversarial_rounds,
)


class SequencedBackend:
    """Returns a scripted sequence of choices, one per call, standing in
    for a challenger LLM that picks a different world each round."""

    def __init__(self, choices: list[str]):
        self.choices = list(choices)

    def narrate(self, prompt: str) -> str:
        return self.choices.pop(0)


def _digest_case(cause: str) -> Case:
    anomaly = Anomaly(
        observation=Observation(f"a divergent digest attributed to {cause}"),
        baseline="sealed result must be bit-for-bit identical",
        deviation="digest differs by run",
    )
    case = Case(anomaly)
    rival = Hypothesis(f"rival-for-{cause}", explains=anomaly.deviation)
    rival.predict("an unrelated cause would not reproduce under reordering", lambda: False)
    case.rival(rival)
    hypothesis = Hypothesis(cause, explains=anomaly.deviation)
    hypothesis.predict("digest changes under reordering", lambda: True)
    case.conclude(hypothesis)
    return case


def _explained_by_float(case: Case) -> bool:
    return case.conclusion is not None and case.conclusion.name.startswith("float")


def _law() -> Law:
    return Law(
        "floats-cause-digest-drift",
        statement="every digest-drift case is caused by a float in the decision path",
        predicate=_explained_by_float,
    )


def _worlds() -> list[World]:
    return [
        World("float-a", "a float sneaks into a running total", lambda: _digest_case("float-a")),
        World("float-b", "a float sneaks into an average", lambda: _digest_case("float-b")),
        World("clock-skew", "unsynchronized clocks reorder events", lambda: _digest_case("clock-skew")),
        World("network-retry", "a retried request is double-counted", lambda: _digest_case("network-retry")),
    ]


def test_law_survives_every_world_if_the_challenger_only_picks_floats():
    law = _law()
    backend = SequencedBackend(["float-a", "float-b"])
    rounds = run_adversarial_rounds(law, _worlds()[:2], backend)

    assert [r.verdict for r in rounds] == [Verdict.CONFIRMED, Verdict.CONFIRMED]
    assert law.support == 2
    assert not law.falsified


def test_challenger_breaks_the_law_and_the_loop_stops_immediately():
    law = _law()
    backend = SequencedBackend(["float-a", "clock-skew", "network-retry"])
    rounds = run_adversarial_rounds(law, _worlds(), backend)

    # stops at clock-skew: network-retry is never reached
    assert [r.world.name for r in rounds] == ["float-a", "clock-skew"]
    assert [r.verdict for r in rounds] == [Verdict.CONFIRMED, Verdict.REFUTED]
    assert law.falsified
    assert law.support == 1
    assert len(law.counterexamples) == 1


def test_a_world_cannot_be_picked_twice():
    law = _law()
    # after float-a is tried, it is removed from the menu -- picking it
    # again should be rejected rather than silently re-run
    backend = SequencedBackend(["float-a", "float-a"])
    with pytest.raises(UnknownWorldError):
        run_adversarial_rounds(law, _worlds()[:2], backend)


def test_unknown_world_name_is_rejected_not_guessed():
    law = _law()
    backend = SequencedBackend(["a-world-that-was-never-registered"])
    with pytest.raises(UnknownWorldError):
        run_adversarial_rounds(law, _worlds(), backend)


def test_max_rounds_caps_the_loop_even_if_the_law_would_survive():
    law = _law()
    backend = SequencedBackend(["float-a", "float-b"])
    rounds = run_adversarial_rounds(law, _worlds()[:2], backend, max_rounds=1)

    assert len(rounds) == 1
    assert law.support == 1
    assert not law.falsified
