"""Run once: a real LLM proposes candidate hypotheses from free text.

Confirms end to end that propose_hypotheses() parses real model output,
and that the resulting ProposedHypothesis objects are inert until a human
(here, this script) supplies the actual check.
"""

from pathlib import Path

from openai import OpenAI

from triad import Anomaly, Case, Observation, OpenAIBackend, Verdict, propose_hypotheses

KEY_FILE = Path.home() / "Desktop" / "openai.txt"


def seal(values: list[float]) -> str:
    total = 0.0
    for v in values:
        total += v
    return f"{total:.17g}"


def main() -> None:
    anomaly = Anomaly(
        observation=Observation(
            "a nightly batch job's summary total differs by a few cents "
            "between two runs over the exact same input file"
        ),
        baseline="the same input must produce the same summary total every time",
        deviation="summary total differs between runs on identical input",
    )

    api_key = KEY_FILE.read_text().strip()
    client = OpenAI(api_key=api_key, base_url="https://api.openai.com/v1")
    backend = OpenAIBackend(client, model="gpt-4o-mini")

    proposals = propose_hypotheses(anomaly, backend, n=3)
    print(f"--- {len(proposals)} proposals from the model ---")
    for p in proposals:
        print(f"- {p.name}: {p.explains}")
        print(f"  predicts: {p.predicted_statement}")

    # a human (this script) decides which proposal is worth wiring up, and
    # supplies the actual mechanism -- the model's text never does this itself
    float_like = next((p for p in proposals if "float" in p.name or "round" in p.name), None)
    if float_like is None:
        print("\n(no float/rounding-flavored proposal this time; skipping the wire-up demo)")
        return

    hypothesis = float_like.to_hypothesis(
        lambda: seal([0.1, 0.2, 0.3]) != seal([0.3, 0.2, 0.1])
    )
    print(f"\n--- wired up {hypothesis.name!r} with a real check ---")
    print("induct():", hypothesis.induct())
    assert hypothesis.induct() in (Verdict.CONFIRMED, Verdict.REFUTED)


if __name__ == "__main__":
    main()
