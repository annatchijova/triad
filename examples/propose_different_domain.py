"""Does propose_hypotheses generalize past software, or is the prompt
secretly engineering-shaped?

build_proposal_prompt() talks about "an engineering anomaly" and a
"checkable prediction." Every example and test so far has been a software
determinism bug. This script feeds it a domain with no code, no digests,
and no deploys at all, to see whether the proposals that come back are
still genuinely falsifiable claims, or whether the prompt's framing drags
the model toward software-shaped answers regardless of the actual anomaly.

No ground-truth check is wired up here (there is no real sourdough starter
to test against) -- this only evaluates whether the proposal layer and its
prompt produce usable, falsifiable candidates outside software, not
whether triad's full Case/Law machinery runs end to end on it.
"""

from pathlib import Path

from openai import OpenAI

from triad import Anomaly, Observation, OpenAIBackend, propose_hypotheses

KEY_FILE = Path.home() / "Desktop" / "openai.txt"


def main() -> None:
    anomaly = Anomaly(
        observation=Observation(
            "a home sourdough starter, fed the same ratio of flour, water, "
            "and starter every day at the same time, sometimes doubles in "
            "4 hours and sometimes takes 9, with no change to the recipe"
        ),
        baseline="under an identical measured ratio, the starter should rise "
        "in roughly the same window every day",
        deviation="rise time varies more than 2x day to day despite identical "
        "measured inputs",
    )

    api_key = KEY_FILE.read_text().strip()
    client = OpenAI(api_key=api_key, base_url="https://api.openai.com/v1")
    backend = OpenAIBackend(client, model="gpt-4o-mini")

    proposals = propose_hypotheses(anomaly, backend, n=4)

    print(f"--- {len(proposals)} proposals for a non-software anomaly ---")
    for p in proposals:
        print(f"- {p.name}")
        print(f"  explains: {p.explains}")
        print(f"  predicts: {p.predicted_statement}")
        print()


if __name__ == "__main__":
    main()
