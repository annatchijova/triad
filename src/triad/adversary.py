"""Adversarial testing: let an LLM try to break an accepted Law.

The challenger does not get to invent new mechanism, any more than the
proposer in propose.py does. It picks a scenario by name from a closed,
pre-registered menu of Worlds -- each World is deterministic code, written
in advance, that builds a real concluded Case with a known ground-truth
cause. The LLM's only power is which known world to try, and in what
order; a name outside the menu is rejected rather than guessed at, and a
world already tried is removed from the menu so it cannot be repeated.

This keeps the same shape as the rest of triad: the model searches, the
code decides. A Law either survives every world in the menu, or breaks on
one of them -- and the break is a real counterexample from a real World,
never an assertion from the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .core import Case, Law, Verdict
from .narrate import NarrationBackend


class UnknownWorldError(Exception):
    """Raised when the challenger names a world outside the current menu
    (including a world already tried and removed from it)."""


@dataclass(frozen=True)
class World:
    """A ground-truth scenario. `build()` is ordinary deterministic code --
    no LLM output reaches it -- that returns an already-concluded Case."""

    name: str
    description: str
    build: Callable[[], Case]


@dataclass(frozen=True)
class Round:
    world: World
    verdict: Verdict


def build_challenge_prompt(law: Law, worlds: list[World], history: list[str]) -> str:
    menu = "\n".join(f"- {w.name}: {w.description}" for w in worlds)
    tried = ", ".join(history) if history else "(none yet)"
    return (
        "A general rule (law) has held so far in an engineering "
        "investigation. Your job is to try to break it by picking, from "
        "the menu below, the scenario you believe is most likely to "
        "violate it. You cannot invent a new scenario -- you may only "
        "choose one of the listed names, exactly as written, with nothing "
        "else in your response.\n\n"
        f"Law: {law.statement}\n"
        f"Already tried, and did not break it: {tried}\n\n"
        f"Menu of available scenarios:\n{menu}\n\n"
        "Respond with only the exact name of the scenario you are choosing."
    )


def pick_world(
    law: Law, worlds: list[World], history: list[str], backend: NarrationBackend
) -> World:
    prompt = build_challenge_prompt(law, worlds, history)
    choice = backend.narrate(prompt).strip()
    by_name = {w.name: w for w in worlds}
    if choice not in by_name:
        raise UnknownWorldError(
            f"challenger named {choice!r}, which is not in the current menu: "
            f"{sorted(by_name)}"
        )
    return by_name[choice]


def run_adversarial_rounds(
    law: Law,
    worlds: list[World],
    backend: NarrationBackend,
    max_rounds: int | None = None,
) -> list[Round]:
    """Run the challenger against `law` until it breaks it, runs out of
    worlds, or hits max_rounds. Stops immediately on the first REFUTED
    round: a falsified law refuses further testing anyway (see core.Law)."""
    rounds: list[Round] = []
    remaining = list(worlds)
    history: list[str] = []
    limit = max_rounds if max_rounds is not None else len(worlds)

    while remaining and len(rounds) < limit:
        chosen = pick_world(law, remaining, history, backend)
        case = chosen.build()
        verdict = law.test(case)
        rounds.append(Round(chosen, verdict))
        history.append(chosen.name)
        remaining = [w for w in remaining if w.name != chosen.name]
        if verdict is Verdict.REFUTED:
            break
    return rounds
