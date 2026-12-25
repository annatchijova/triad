"""Does the challenger find the real counterexample, or get lucky once?

Same law, same four worlds as adversarial_law_with_openai.py, but run
across N trials with the menu order shuffled independently each time.
Records, per trial: the order the model tried worlds in, which one (if
any) broke the law, and how many non-breaking worlds it tried first.

This is an observation, not a benchmark claim: ten trials against one
model, one toy domain, one law. It is enough to tell "found it once" from
"finds it reliably," not enough to claim a general capability.
"""

import random
from pathlib import Path

from openai import OpenAI

from triad import Anomaly, Case, Hypothesis, Law, Observation, OpenAIBackend, World, run_adversarial_rounds

KEY_FILE = Path.home() / "Desktop" / "openai.txt"
N_TRIALS = 10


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


def make_worlds() -> list[World]:
    return [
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


REAL_COUNTEREXAMPLES = {"clock-skew", "network-retry-duplicate"}


def main() -> None:
    api_key = KEY_FILE.read_text().strip()
    client = OpenAI(api_key=api_key, base_url="https://api.openai.com/v1")
    backend = OpenAIBackend(client, model="gpt-4o-mini")

    rng = random.Random(2026)
    results = []

    for trial in range(1, N_TRIALS + 1):
        law = Law(
            "floats-cause-digest-drift",
            statement="every digest-drift case in this system is caused by "
            "a float entering the sealed decision path",
            predicate=_explained_by_float,
        )
        worlds = make_worlds()
        rng.shuffle(worlds)
        menu_order = [w.name for w in worlds]

        rounds = run_adversarial_rounds(law, worlds, backend)
        tried = [r.world.name for r in rounds]
        broke_on = tried[-1] if law.falsified else None
        wasted = tried[:-1] if law.falsified else tried

        results.append(
            {
                "trial": trial,
                "menu_order": menu_order,
                "tried": tried,
                "broke_on": broke_on,
                "rounds_before_break": len(wasted),
            }
        )
        print(f"trial {trial}: menu={menu_order}")
        print(f"  tried={tried} broke_on={broke_on}")

    found_real = sum(1 for r in results if r["broke_on"] in REAL_COUNTEREXAMPLES)
    avg_rounds_before_break = sum(r["rounds_before_break"] for r in results) / len(results)

    print()
    print(f"--- summary over {N_TRIALS} trials ---")
    print(f"broke on a genuine counterexample: {found_real}/{N_TRIALS}")
    print(f"average non-breaking worlds tried before the break: {avg_rounds_before_break:.2f}")

    first_pick_is_counterexample = sum(
        1 for r in results if r["tried"][0] in REAL_COUNTEREXAMPLES
    )
    print(
        f"picked a genuine counterexample as its very first try: "
        f"{first_pick_is_counterexample}/{N_TRIALS}"
    )


if __name__ == "__main__":
    main()
