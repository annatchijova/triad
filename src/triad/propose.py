"""Let an LLM generate candidate hypotheses -- as inert text, never as code.

An LLM can read a free-text anomaly and suggest plausible explanations and
what each one would imply if true. That is a reasonable thing to delegate:
generating candidates is exactly the kind of search a model is good at.
What it must never do is decide which candidate wins, or supply the actual
mechanism that tests one.

A ProposedHypothesis therefore has exactly three string fields -- a name,
what it explains, and a predicted_statement in prose. There is no `check`
field and no code field of any kind, so nothing the backend writes, no
matter how it is phrased ("check: eval(...)", a fenced code block, JSON
with extra keys), can become an executable test by itself. The only path
from a proposal to a real, inductable Hypothesis is `to_hypothesis()`,
which requires the caller to supply the Callable[[], bool] directly. That
call site is where a human, or other deterministic code, decides what the
prediction actually checks -- and it is a step the LLM's own output cannot
reach into or skip.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from .core import Anomaly, Hypothesis
from .narrate import NarrationBackend


class MalformedProposalError(Exception):
    """Raised when the backend's output cannot be parsed as proposals.

    Treated as zero usable proposals, never as a guess at what was meant.
    """


@dataclass(frozen=True)
class ProposedHypothesis:
    name: str
    explains: str
    predicted_statement: str

    def to_hypothesis(self, check: Callable[[], bool]) -> Hypothesis:
        """The only way a proposal becomes a real, testable Hypothesis.

        `check` must be supplied here by the caller. It is never derived
        from the LLM's own text, no matter how precisely that text reads.
        """
        hypothesis = Hypothesis(self.name, explains=self.explains)
        hypothesis.predict(self.predicted_statement, check)
        return hypothesis


def build_proposal_prompt(anomaly: Anomaly, n: int) -> str:
    return (
        f"An anomaly was observed. Propose up to {n} distinct, plausible "
        "candidate explanations.\n\n"
        f"Baseline (expected behavior): {anomaly.baseline}\n"
        f"Deviation observed: {anomaly.deviation}\n"
        f"Firsthand observation: {anomaly.observation.description}\n\n"
        "For each candidate, give:\n"
        '- "name": a short machine-safe identifier (lowercase, hyphens, no spaces)\n'
        '- "explains": what it explains, in one sentence\n'
        '- "predicted_statement": one concrete consequence that follows IF '
        "THIS EXPLANATION IS TRUE -- something that would happen BECAUSE of "
        "this specific cause, not a description of what would stay the same "
        "if this cause were absent. Get the direction right: state what the "
        "cause itself produces, not the null case where nothing is wrong.\n\n"
        "Correct example, for an explanation like 'the kitchen is colder on "
        "some mornings': predicted_statement = 'measured room temperature "
        "on slow-rise mornings is lower than on fast-rise mornings' -- this "
        "follows directly from the cause being true.\n"
        "Wrong example (do not write this): predicted_statement = 'rise "
        "time stays the same regardless of room temperature' -- this is "
        "what you would expect if the cause were NOT temperature, which is "
        "the opposite of what we want.\n\n"
        "Respond with ONLY a JSON array, no prose before or after it, in this "
        'exact shape: [{"name": "...", "explains": "...", '
        '"predicted_statement": "..."}]'
    )


MAX_RAW_LENGTH = 50_000  # generous for any real LLM response; rejects pathological input early


def parse_proposals(raw_text: str) -> list[ProposedHypothesis]:
    if len(raw_text) > MAX_RAW_LENGTH:
        raise MalformedProposalError(
            f"backend output was {len(raw_text)} characters, over the "
            f"{MAX_RAW_LENGTH}-character limit; refusing to parse it"
        )

    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[len("json"):]
        text = text.strip()

    try:
        items = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as exc:
        # RecursionError is real: json.loads raises it on sufficiently deep
        # nesting (e.g. thousands of nested arrays) well before the
        # MAX_RAW_LENGTH guard above would catch it on short, deeply
        # nested input such as "[[[[...]]]]"
        raise MalformedProposalError(f"backend output was not valid JSON: {exc}") from exc

    if not isinstance(items, list):
        raise MalformedProposalError("backend output was not a JSON array")

    proposals = []
    for item in items:
        try:
            # only these three keys are ever read, regardless of what else
            # the backend included (a "check" or "code" key, for instance,
            # is silently ignored -- there is no field for it to land in)
            proposals.append(
                ProposedHypothesis(
                    name=str(item["name"]),
                    explains=str(item["explains"]),
                    predicted_statement=str(item["predicted_statement"]),
                )
            )
        except (KeyError, TypeError) as exc:
            raise MalformedProposalError(f"malformed proposal entry: {item!r}") from exc
    return proposals


def propose_hypotheses(
    anomaly: Anomaly, backend: NarrationBackend, n: int = 2
) -> list[ProposedHypothesis]:
    prompt = build_proposal_prompt(anomaly, n)
    raw = backend.narrate(prompt)
    return parse_proposals(raw)
