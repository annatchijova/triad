"""A small type system for Peirce's triad.

Firstness is an Observation: a bare description, no interpretation.
Secondness is an Anomaly: the observation held against a stated baseline.
Thirdness is a Law: the general rule that survives repeated, independently
tested Cases.

The abduction/deduction/induction loop is enforced structurally rather than
described in prose: a Hypothesis with no Prediction cannot be inducted, and a
Case cannot be concluded without first having attempted a rival (the boring,
innocent explanation) and lost.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class Verdict(Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    REFUTED = "refuted"


class RefusalError(Exception):
    """Raised when a conclusion is attempted without satisfying the method."""


class TooCleanError(Exception):
    """Raised when the rival hypothesis explains the anomaly too.

    A symptom that fits the preferred hypothesis perfectly, while the rival
    also accounts for it, is not evidence for either one. It is a signal to
    look harder, not to relax.
    """


@dataclass(frozen=True)
class Observation:
    """Firstness: what was seen, stripped of interpretation."""

    description: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Anomaly:
    """Secondness: the observation read against a stated expectation."""

    observation: Observation
    baseline: str
    deviation: str


@dataclass
class Prediction:
    """A deduced, checkable consequence of a hypothesis."""

    statement: str
    check: Callable[[], bool]
    verdict: Verdict = field(default=Verdict.PENDING, init=False)

    def run(self) -> Verdict:
        self.verdict = Verdict.CONFIRMED if self.check() else Verdict.REFUTED
        return self.verdict


@dataclass
class Hypothesis:
    """Abduction: a candidate explanation, named and falsifiable."""

    name: str
    explains: str
    predictions: list[Prediction] = field(default_factory=list)

    def predict(self, statement: str, check: Callable[[], bool]) -> "Hypothesis":
        self.predictions.append(Prediction(statement, check))
        return self

    def induct(self) -> Verdict:
        """Run every prediction. Refuted if any one of them fails."""
        if not self.predictions:
            raise RefusalError(
                f"hypothesis {self.name!r} has no testable prediction: "
                "a hypothesis with no checkable consequence is not yet "
                "an engineering hypothesis"
            )
        results = [p.run() for p in self.predictions]
        return Verdict.REFUTED if Verdict.REFUTED in results else Verdict.CONFIRMED


class Case:
    """One pass through abduction -> deduction -> induction for one anomaly."""

    def __init__(self, anomaly: Anomaly):
        self.anomaly = anomaly
        self.rival_hypothesis: Hypothesis | None = None
        self.rival_verdict: Verdict | None = None
        self.conclusion: Hypothesis | None = None

    def rival(self, hypothesis: Hypothesis) -> "Case":
        """Attempt the boring, innocent explanation first (Eco's razor)."""
        self.rival_hypothesis = hypothesis
        self.rival_verdict = hypothesis.induct()
        return self

    def conclude(self, hypothesis: Hypothesis, *, accept_tied: bool = False) -> Hypothesis:
        if self.rival_hypothesis is None:
            raise RefusalError(
                "no rival was tested: conclude() requires an attempted "
                "simpler explanation before accepting this one"
            )
        verdict = hypothesis.induct()
        if verdict is not Verdict.CONFIRMED:
            raise RefusalError(
                f"hypothesis {hypothesis.name!r} was refuted by its own predictions"
            )
        if self.rival_verdict is Verdict.CONFIRMED and not accept_tied:
            raise TooCleanError(
                f"rival {self.rival_hypothesis.name!r} also survived induction: "
                f"{hypothesis.name!r} is not yet distinguished from the boring "
                "explanation; pass accept_tied=True only if you can state why "
                "the preferred hypothesis is still better"
            )
        self.conclusion = hypothesis
        return hypothesis


class Law:
    """Thirdness: the general rule, held only as long as nothing refutes it.

    A Law is not a tally of supporting cases; it is a falsifiable claim
    about what every future Case of its kind will conclude. `predicate`
    states that claim as a checkable function of a concluded Case. Each
    `test()` either adds supporting weight or breaks the law outright --
    there is no state in between, and a broken law cannot quietly keep
    collecting support as if nothing happened.
    """

    def __init__(self, name: str, statement: str, predicate: Callable[["Case"], bool]):
        self.name = name
        self.statement = statement
        self.predicate = predicate
        self.cases: list[Case] = []
        self.counterexamples: list[Case] = []

    def test(self, case: Case) -> Verdict:
        if case.conclusion is None:
            raise RefusalError(
                "case has no concluded hypothesis yet: a law cannot be "
                "tested against an unresolved case"
            )
        if self.falsified:
            raise RefusalError(
                f"law {self.name!r} was already falsified by a counterexample; "
                "a broken law cannot accrue further support without being "
                "restated. See .counterexamples and state a narrower law."
            )
        if self.predicate(case):
            self.cases.append(case)
            return Verdict.CONFIRMED
        self.counterexamples.append(case)
        return Verdict.REFUTED

    def attempt_refutation(self, candidates: list[Case]) -> Verdict:
        """Actively try to break the law against a batch of candidate cases,
        stopping at the first one that refutes it rather than finishing the
        batch to accumulate support."""
        for case in candidates:
            if self.test(case) is Verdict.REFUTED:
                return Verdict.REFUTED
        return Verdict.CONFIRMED

    # kept only because it reads naturally when the caller already knows
    # the case will confirm; it still goes through the same falsifiable path
    def absorb(self, case: Case) -> "Law":
        verdict = self.test(case)
        if verdict is Verdict.REFUTED:
            raise RefusalError(
                f"case {case.anomaly.deviation!r} does not satisfy law "
                f"{self.name!r}'s predicate: this is a counterexample, not "
                "support. The law is now falsified; see .counterexamples."
            )
        return self

    @property
    def falsified(self) -> bool:
        return len(self.counterexamples) > 0

    @property
    def support(self) -> int:
        return len(self.cases)

    @property
    def status(self) -> str:
        if self.falsified:
            return "falsified"
        if self.cases:
            return "holding"
        return "untested"
