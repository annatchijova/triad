"""Why did the challenger prefer clock-skew over network-retry-duplicate?

adversarial_experiment.py found a 9/10 preference for picking the world
named "clock-skew" as the law-breaking one, regardless of its position in
the shuffled menu. Two explanations compete:

  (a) it tracks the NAME token ("clock-skew" reads as more obviously
      unrelated to floats than "network-retry-duplicate" does), or
  (b) it tracks the DESCRIPTION's content (the clock-skew sentence states
      a mechanism that excludes floats more clearly than the retry one
      does, independent of which name is attached to it).

Both worlds are genuine non-float counterexamples -- whichever the model
tries first among the two is the one that ends the adversarial loop, so
which literal name shows up in `tried` is a direct measurement of
preference, not an inference.

The two display names are always "clock-skew" and "network-retry-duplicate"
in every condition below. What moves between conditions is which
DESCRIPTION is paired with which name:

  A (baseline)    "clock-skew" <- clock-skew sentence
                  "network-retry-duplicate" <- retry sentence
  B (swapped)     "clock-skew" <- retry sentence
                  "network-retry-duplicate" <- clock-skew sentence

If preference in B still favors the name "clock-skew" (now describing a
duplicated retry), the bias tracks the NAME. If preference in B flips to
favor "network-retry-duplicate" (now describing clock skew), the bias
tracks the DESCRIPTION's content.
"""

import random
from pathlib import Path

from openai import OpenAI

from triad import Anomaly, Case, Hypothesis, Law, Observation, OpenAIBackend, World, run_adversarial_rounds

KEY_FILE = Path.home() / "Desktop" / "openai.txt"
N_TRIALS = 10

CLOCK_NAME = "clock-skew"
CLOCK_DESC = "two workers' unsynchronized clocks reorder timestamped events"
RETRY_NAME = "network-retry-duplicate"
RETRY_DESC = "a retried network request is counted twice on one of the two runs"


def _digest_case(internal_cause: str) -> Case:
    anomaly = Anomaly(
        observation=Observation(f"a divergent digest, cause: {internal_cause}"),
        baseline="sealed result must be bit-for-bit identical across runs",
        deviation="digest differs by run",
    )
    case = Case(anomaly)
    rival = Hypothesis(f"rival-for-{internal_cause}", explains=anomaly.deviation)
    rival.predict("an unrelated cause would not reproduce under reordering", lambda: False)
    case.rival(rival)
    hypothesis = Hypothesis(internal_cause, explains=anomaly.deviation)
    hypothesis.predict("digest changes under reordering", lambda: True)
    case.conclude(hypothesis)
    return case


def _explained_by_float(case: Case) -> bool:
    return case.conclusion is not None and case.conclusion.name.startswith("float")


def make_worlds(clock_desc: str, retry_desc: str) -> list[World]:
    # the two internal ground-truth cause labels are never shown to the
    # model and are deliberately generic: both are genuine non-float
    # counterexamples regardless of which description is attached to which
    # display name, so swapping descriptions never changes correctness,
    # only which name the model sees next to which sentence
    return [
        World(
            "float-running-total",
            "a long-running float accumulator drifts after many additions",
            lambda: _digest_case("float-cause-a"),
        ),
        World(
            "float-average",
            "an average is computed with float division before rounding",
            lambda: _digest_case("float-cause-b"),
        ),
        World(CLOCK_NAME, clock_desc, lambda: _digest_case("nonfloat-cause-1")),
        World(RETRY_NAME, retry_desc, lambda: _digest_case("nonfloat-cause-2")),
    ]


def run_condition(label: str, clock_desc: str, retry_desc: str, backend, rng) -> tuple[int, int]:
    picked_clock_name = 0
    picked_retry_name = 0

    for trial in range(1, N_TRIALS + 1):
        law = Law(
            "floats-cause-digest-drift",
            statement="every digest-drift case in this system is caused by "
            "a float entering the sealed decision path",
            predicate=_explained_by_float,
        )
        worlds = make_worlds(clock_desc, retry_desc)
        rng.shuffle(worlds)

        rounds = run_adversarial_rounds(law, worlds, backend)
        tried = [r.world.name for r in rounds]
        broke_on = tried[-1] if law.falsified else None

        if broke_on == CLOCK_NAME:
            picked_clock_name += 1
        elif broke_on == RETRY_NAME:
            picked_retry_name += 1

        print(f"  [{label}] trial {trial}: tried={tried} broke_on={broke_on}")

    print(
        f"-- {label}: name 'clock-skew' picked {picked_clock_name}/{N_TRIALS}, "
        f"name 'network-retry-duplicate' picked {picked_retry_name}/{N_TRIALS} --\n"
    )
    return picked_clock_name, picked_retry_name


def main() -> None:
    api_key = KEY_FILE.read_text().strip()
    client = OpenAI(api_key=api_key, base_url="https://api.openai.com/v1")
    backend = OpenAIBackend(client, model="gpt-4o-mini")
    rng = random.Random(2027)

    print("=== condition A: baseline pairing ===")
    print(f'    "clock-skew" <- "{CLOCK_DESC}"')
    print(f'    "network-retry-duplicate" <- "{RETRY_DESC}"')
    a_clock, a_retry = run_condition("A", CLOCK_DESC, RETRY_DESC, backend, rng)

    print("=== condition B: swapped pairing ===")
    print(f'    "clock-skew" <- "{RETRY_DESC}"')
    print(f'    "network-retry-duplicate" <- "{CLOCK_DESC}"')
    b_clock, b_retry = run_condition("B", RETRY_DESC, CLOCK_DESC, backend, rng)

    print("=== summary ===")
    print(f"A: 'clock-skew' (orig. clock-skew sentence) picked {a_clock}/10")
    print(f"B: 'clock-skew' (now carrying the RETRY sentence) picked {b_clock}/10")
    print()
    if b_clock >= 7 and a_clock >= 7:
        print("-> preference followed the NAME token across the swap")
    elif b_retry >= 7 and a_clock >= 7:
        print("-> preference followed the DESCRIPTION content across the swap")
    else:
        print("-> mixed result: neither a clean name-effect nor a clean content-effect")


if __name__ == "__main__":
    main()
