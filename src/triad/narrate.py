"""Narration: an LLM may describe a concluded Case, never revise it.

The backend receives a frozen, read-only digest of the Case -- never the
Case object itself -- so there is no attribute to mutate and no path back
into Hypothesis, Prediction, or Law. Swapping the backend (a stub, a local
model, a hosted API) must change only the wording of the output, never the
`conclusion`, `rival_verdict`, or any other sealed field on the Case it was
built from. That invariant is what test_narrate.py checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .core import Case, RefusalError


@dataclass(frozen=True)
class CaseDigest:
    """A sealed, read-only view of a concluded Case."""

    baseline: str
    deviation: str
    rival_name: str
    rival_verdict: str
    conclusion_name: str
    conclusion_explains: str


def seal_for_narration(case: Case) -> CaseDigest:
    if case.conclusion is None:
        raise RefusalError("cannot narrate a case with no conclusion")
    return CaseDigest(
        baseline=case.anomaly.baseline,
        deviation=case.anomaly.deviation,
        rival_name=case.rival_hypothesis.name if case.rival_hypothesis else "(none)",
        rival_verdict=case.rival_verdict.value if case.rival_verdict else "(none)",
        conclusion_name=case.conclusion.name,
        conclusion_explains=case.conclusion.explains,
    )


def build_prompt(digest: CaseDigest) -> str:
    return (
        "You are narrating an already-concluded engineering investigation. "
        "Every fact below is fixed and already decided; you must not alter, "
        "second-guess, hedge on, or propose an alternative to any of them. "
        "Your only task is to put them into one clear paragraph for a human "
        "reader, in plain prose, with no bullet points.\n\n"
        f"Expected baseline behavior: {digest.baseline}\n"
        f"Deviation observed: {digest.deviation}\n"
        f"Rival (simpler) hypothesis attempted first: {digest.rival_name} "
        f"(verdict: {digest.rival_verdict})\n"
        f"Concluded cause: {digest.conclusion_name} -- {digest.conclusion_explains}\n\n"
        "Write the paragraph now."
    )


class NarrationBackend(Protocol):
    def narrate(self, prompt: str) -> str: ...


class StubBackend:
    """Deterministic, offline backend: for tests and for callers without
    API access. Proves the narration path works with zero network calls."""

    def narrate(self, prompt: str) -> str:
        last_line = [line for line in prompt.splitlines() if line.strip()][-1]
        return f"[stub] {last_line}"


class OpenAIBackend:
    """Wraps an OpenAI-compatible chat client. Constructed lazily so that
    importing this module never requires an API key or network access.

    `client` is intentionally typed as Any: it only needs to expose the
    same `.chat.completions.create(...)` shape as the real `openai.OpenAI`
    client, and this module must not force that package as a hard
    dependency just to type-check.
    """

    def __init__(self, client: Any, model: str = "gpt-4o-mini"):
        self.client = client
        self.model = model

    def narrate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6,
        )
        content = response.choices[0].message.content
        if not isinstance(content, str):
            # a real possibility, not a hypothetical: the Chat Completions
            # API can return a null content field (e.g. a tool-call-only
            # response), and silently returning that here would violate
            # this method's str contract and surface as a confusing
            # failure much further downstream
            raise RuntimeError(
                f"backend returned no usable text content (message.content was "
                f"{content!r}); check whether the model tried to call a tool "
                "instead of replying"
            )
        return content


def narrate(case: Case, backend: NarrationBackend) -> str:
    digest = seal_for_narration(case)
    prompt = build_prompt(digest)
    return backend.narrate(prompt)
