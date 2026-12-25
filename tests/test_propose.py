import dataclasses
import json

import pytest

from triad import (
    Anomaly,
    Case,
    MalformedProposalError,
    Observation,
    ProposedHypothesis,
    Verdict,
    propose_hypotheses,
)


def _anomaly() -> Anomaly:
    return Anomaly(
        observation=Observation("two runs produced different digests"),
        baseline="a sealed result must be bit-for-bit identical across runs",
        deviation="digest differs by run",
    )


class ScriptedBackend:
    """A stub that returns a fixed string, standing in for any LLM call."""

    def __init__(self, text: str):
        self.text = text

    def narrate(self, prompt: str) -> str:
        return self.text


def test_proposed_hypothesis_has_only_three_string_fields():
    fields = {f.name for f in dataclasses.fields(ProposedHypothesis)}
    assert fields == {"name", "explains", "predicted_statement"}
    for f in dataclasses.fields(ProposedHypothesis):
        assert f.type == "str" or f.type is str


def test_propose_parses_a_well_formed_json_array():
    backend = ScriptedBackend(
        json.dumps(
            [
                {
                    "name": "float-in-path",
                    "explains": "digest differs by run",
                    "predicted_statement": "reordering the inputs changes the digest",
                },
                {
                    "name": "clock-skew",
                    "explains": "digest differs by run",
                    "predicted_statement": "digest is stable if the clock is frozen",
                },
            ]
        )
    )
    proposals = propose_hypotheses(_anomaly(), backend, n=2)
    assert len(proposals) == 2
    assert proposals[0].name == "float-in-path"
    assert proposals[1].name == "clock-skew"


def test_propose_tolerates_a_fenced_code_block():
    backend = ScriptedBackend(
        "```json\n"
        '[{"name": "a", "explains": "b", "predicted_statement": "c"}]'
        "\n```"
    )
    proposals = propose_hypotheses(_anomaly(), backend)
    assert proposals == [ProposedHypothesis("a", "b", "c")]


def test_malformed_output_raises_instead_of_guessing():
    backend = ScriptedBackend("I think it might be a float, honestly not sure.")
    with pytest.raises(MalformedProposalError):
        propose_hypotheses(_anomaly(), backend)


def test_non_array_json_raises():
    backend = ScriptedBackend(json.dumps({"name": "a", "explains": "b"}))
    with pytest.raises(MalformedProposalError):
        propose_hypotheses(_anomaly(), backend)


def test_extra_fields_from_the_backend_are_ignored_not_executed():
    """A backend could try to smuggle a 'check' or 'code' field into its
    JSON. Nothing in ProposedHypothesis has a slot for it, so it is simply
    dropped -- never eval'd, never stored, never reachable."""
    backend = ScriptedBackend(
        json.dumps(
            [
                {
                    "name": "float-in-path",
                    "explains": "digest differs by run",
                    "predicted_statement": "reordering changes the digest",
                    "check": "__import__('os').system('rm -rf /')",
                    "code": "eval(1/0)",
                }
            ]
        )
    )
    proposals = propose_hypotheses(_anomaly(), backend)
    assert len(proposals) == 1
    proposal = proposals[0]
    assert not hasattr(proposal, "check")
    assert not hasattr(proposal, "code")
    assert dataclasses.asdict(proposal) == {
        "name": "float-in-path",
        "explains": "digest differs by run",
        "predicted_statement": "reordering changes the digest",
    }


def test_to_hypothesis_requires_a_caller_supplied_check():
    proposal = ProposedHypothesis(
        name="float-in-path",
        explains="digest differs by run",
        predicted_statement="reordering the inputs changes the digest",
    )

    def seal(values):
        total = 0.0
        for v in values:
            total += v
        return f"{total:.17g}"

    hypothesis = proposal.to_hypothesis(
        lambda: seal([0.1, 0.2, 0.3]) != seal([0.3, 0.2, 0.1])
    )
    assert hypothesis.induct() is Verdict.CONFIRMED


def test_full_loop_llm_proposes_triad_still_gates_the_conclusion():
    """The LLM's proposal text alone is never enough to reach a conclusion:
    it still has to pass through rival-first induction like any other
    hand-written Hypothesis."""
    anomaly = _anomaly()
    backend = ScriptedBackend(
        json.dumps(
            [
                {
                    "name": "dict-key-order",
                    "explains": anomaly.deviation,
                    "predicted_statement": "dicts with different insertion order compare unequal",
                },
                {
                    "name": "float-in-path",
                    "explains": anomaly.deviation,
                    "predicted_statement": "reordering the inputs changes the digest",
                },
            ]
        )
    )
    proposals = propose_hypotheses(anomaly, backend)

    checks = {
        "dict-key-order": lambda: {"a": 1, "b": 2} != {"b": 2, "a": 1},
        "float-in-path": lambda: True,
    }
    hypotheses = {p.name: p.to_hypothesis(checks[p.name]) for p in proposals}

    case = Case(anomaly)
    case.rival(hypotheses["dict-key-order"])
    assert case.rival_verdict is Verdict.REFUTED  # the LLM's rival loses on its own merits

    conclusion = case.conclude(hypotheses["float-in-path"])
    assert conclusion.name == "float-in-path"
