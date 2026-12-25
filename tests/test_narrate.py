import pytest

from triad import (
    Anomaly,
    Case,
    Hypothesis,
    Observation,
    RefusalError,
    StubBackend,
    narrate,
    seal_for_narration,
)


def _concluded_case() -> Case:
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
    case.rival(rival)
    cause = Hypothesis("float-in-decision-path", explains=anomaly.deviation)
    cause.predict("reordering changes the digest", lambda: True)
    case.conclude(cause)
    return case


def test_cannot_narrate_an_unconcluded_case():
    anomaly = Anomaly(observation=Observation("x"), baseline="y", deviation="z")
    with pytest.raises(RefusalError):
        seal_for_narration(Case(anomaly))


def test_digest_exposes_no_path_back_into_the_case():
    case = _concluded_case()
    digest = seal_for_narration(case)
    # frozen: no attribute on the digest can be reassigned
    with pytest.raises(Exception):
        digest.conclusion_name = "tampered"


def test_narration_cannot_change_the_sealed_conclusion():
    case = _concluded_case()
    sealed_conclusion = case.conclusion
    sealed_rival_verdict = case.rival_verdict

    narrate(case, StubBackend())

    assert case.conclusion is sealed_conclusion
    assert case.rival_verdict is sealed_rival_verdict


def test_swapping_backend_changes_only_wording_not_the_facts():
    case = _concluded_case()
    digest_before = seal_for_narration(case)

    class LoudBackend:
        def narrate(self, prompt: str) -> str:
            return prompt.upper()

    class QuietBackend:
        def narrate(self, prompt: str) -> str:
            return "..."

    text_a = narrate(case, StubBackend())
    text_b = narrate(case, LoudBackend())
    text_c = narrate(case, QuietBackend())

    assert text_a != text_b != text_c

    digest_after = seal_for_narration(case)
    assert digest_before == digest_after
