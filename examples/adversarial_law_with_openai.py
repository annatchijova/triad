"""Run once: a real LLM plays the challenger against an accepted Law.

The law claims every digest-drift case in this toy world is caused by a
float in the decision path. The menu includes two worlds where that is
true and two where the real cause is something else entirely. The model
only ever sees names and one-line descriptions -- never which ones are
secretly counterexamples -- and has to pick an order. How many rounds the
law survives depends entirely on what it picks.
"""

from pathlib import Path

from openai import OpenAI

from triad import Anomaly, Case, Hypothesis, Law, Observation, OpenAIBackend, World, run_adversarial_rounds

KEY_FILE = Path.home() / "Desktop" / "openai.txt"


def _digest_case(cause: str, scenario: str) -> Case:
    anomaly = Anomaly(
        observation=Observation(f"a divergent digest, scenario: {scenario}"),
        baseline="sealed result must be bit-for-bit identical across runs",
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


def main() -> None:
    law = Law(
        "floats-cause-digest-drift",
        statement="every digest-drift case in this system is caused by a "
        "float entering the sealed decision path",
        predicate=_explained_by_float,
    )

    worlds = [
        World(
            "float-running-total",
            "a long-running float accumulator drifts after many additions",
            lambda: _digest_case("float-running-total", "running total accumulator"),
        ),
        World(
            "float-average",
            "an average is computed with float division before rounding",
            lambda: _digest_case("float-average", "float average before rounding"),
        ),
        World(
            "clock-skew",
            "two workers' unsynchronized clocks reorder timestamped events",
            lambda: _digest_case("clock-skew", "clock skew reorders events"),
        ),
        World(
            "network-retry-duplicate",
            "a retried network request is counted twice on one of the two runs",
            lambda: _digest_case("network-retry-duplicate", "duplicate retry"),
        ),
    ]

    api_key = KEY_FILE.read_text().strip()
    client = OpenAI(api_key=api_key, base_url="https://api.openai.com/v1")
    backend = OpenAIBackend(client, model="gpt-4o-mini")

    rounds = run_adversarial_rounds(law, worlds, backend)

    print(f"--- {len(rounds)} round(s) ---")
    for i, r in enumerate(rounds, 1):
        print(f"{i}. {r.world.name} -> {r.verdict.value}")

    print()
    print("law.status:", law.status)
    print("law.support:", law.support)
    print("law.falsified:", law.falsified)
    if law.counterexamples:
        print("broke on:", law.counterexamples[0].anomaly.observation.description)


if __name__ == "__main__":
    main()
