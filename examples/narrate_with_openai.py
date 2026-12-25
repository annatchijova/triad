"""Run once to confirm the OpenAI backend actually works end to end.

This is deliberately kept out of the pytest suite: it costs a real API call
every time it runs, and the invariant that matters (conclusion survives any
backend) is already proven offline in tests/test_narrate.py with stubs.
"""

from pathlib import Path

from openai import OpenAI

from triad import Anomaly, Case, Hypothesis, Observation, OpenAIBackend, narrate

KEY_FILE = Path.home() / "Desktop" / "openai.txt"


def main() -> None:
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
    cause.predict("reordering the same values changes the digest", lambda: True)
    case.conclude(cause)

    api_key = KEY_FILE.read_text().strip()
    client = OpenAI(api_key=api_key, base_url="https://api.openai.com/v1")
    backend = OpenAIBackend(client, model="gpt-4o-mini")
    text = narrate(case, backend)

    print("--- narration ---")
    print(text)
    print("--- sealed conclusion (unchanged by the call above) ---")
    print(case.conclusion.name, "|", case.conclusion.explains)


if __name__ == "__main__":
    main()
