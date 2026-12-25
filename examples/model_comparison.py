"""Does the adversarial world-selection preference depend on which model
plays the challenger, or does it hold across models?

adversarial_experiment.py found, for gpt-4o-mini specifically: 10/10 broke
the law on a genuine counterexample, 9/10 of those specifically picked
"clock-skew" over "network-retry-duplicate". This reruns the same law,
same four worlds, same menu-reshuffling design against two other models
available on this account (gpt-4o, gpt-4.1-mini), at a smaller trial count
per model to keep this a quick comparison rather than a full replication.
"""

import random
from pathlib import Path

from openai import OpenAI

from triad import Anomaly, Case, Hypothesis, Law, Observation, OpenAIBackend, World, run_adversarial_rounds

KEY_FILE = Path.home() / "Desktop" / "openai.txt"
N_TRIALS_PER_MODEL = 8
MODELS = ["gpt-4o", "gpt-4.1-mini"]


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


def run_for_model(model: str, client: OpenAI, rng: random.Random) -> None:
    backend = OpenAIBackend(client, model=model)
    broke_on_real = 0
    broke_on_clock = 0
    broke_on_retry = 0
    first_try_real = 0

    for trial in range(1, N_TRIALS_PER_MODEL + 1):
        law = Law(
            "floats-cause-digest-drift",
            statement="every digest-drift case in this system is caused by "
            "a float entering the sealed decision path",
            predicate=_explained_by_float,
        )
        worlds = make_worlds()
        rng.shuffle(worlds)

        rounds = run_adversarial_rounds(law, worlds, backend)
        tried = [r.world.name for r in rounds]
        broke_on = tried[-1] if law.falsified else None

        if broke_on in REAL_COUNTEREXAMPLES:
            broke_on_real += 1
        if broke_on == "clock-skew":
            broke_on_clock += 1
        elif broke_on == "network-retry-duplicate":
            broke_on_retry += 1
        if tried and tried[0] in REAL_COUNTEREXAMPLES:
            first_try_real += 1

        print(f"  [{model}] trial {trial}: tried={tried} broke_on={broke_on}")

    print(
        f"-- {model}: real counterexample {broke_on_real}/{N_TRIALS_PER_MODEL}, "
        f"first-try {first_try_real}/{N_TRIALS_PER_MODEL}, "
        f"clock-skew {broke_on_clock}/{N_TRIALS_PER_MODEL}, "
        f"network-retry {broke_on_retry}/{N_TRIALS_PER_MODEL} --\n"
    )


def main() -> None:
    api_key = KEY_FILE.read_text().strip()
    client = OpenAI(api_key=api_key, base_url="https://api.openai.com/v1")
    rng = random.Random(2028)

    print("(gpt-4o-mini reference, from adversarial_experiment.py: real 10/10, "
          "first-try 5/10, clock-skew 9/10, network-retry 1/10)\n")

    for model in MODELS:
        run_for_model(model, client, rng)


if __name__ == "__main__":
    main()
