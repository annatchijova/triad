"""Property-based hardening for parse_proposals.

tests/test_propose.py checks specific, hand-crafted inputs (one fenced
block, one injection attempt, one malformed string). This file asks the
same questions across thousands of generated inputs instead of the ones a
human thought to write, because "I tried one adversarial payload and it
was rejected" is a much weaker claim than "no input in this space produces
anything other than a clean result or MalformedProposalError."

Note: `hypothesis` here is the property-based testing library (PyPI:
hypothesis), unrelated to this project's own `Hypothesis` class in
triad.core -- the name collision is coincidental and confined to this
file's imports.
"""

import dataclasses
import json

from hypothesis import given, settings
from hypothesis import strategies as st

from triad.propose import MAX_RAW_LENGTH, MalformedProposalError, parse_proposals


@given(st.text(max_size=2000))
@settings(max_examples=500)
def test_arbitrary_text_never_raises_anything_but_malformed_proposal_error(raw):
    try:
        parse_proposals(raw)
    except MalformedProposalError:
        pass
    # any other exception type escaping here is a real bug in the parser,
    # not expected test behavior -- let it fail the test loudly


@given(st.integers(min_value=1, max_value=12000))
@settings(max_examples=25, deadline=None)
def test_deeply_nested_arrays_never_raise_a_bare_recursion_error(depth):
    raw = "[" * depth + "]" * depth
    try:
        parse_proposals(raw)
    except MalformedProposalError:
        pass


proposal_entry = st.fixed_dictionaries(
    {
        "name": st.text(max_size=200),
        "explains": st.text(max_size=500),
        "predicted_statement": st.text(max_size=500),
    }
)


@given(st.lists(proposal_entry, max_size=10))
@settings(max_examples=200)
def test_well_formed_arrays_always_round_trip_exactly(entries):
    raw = json.dumps(entries)
    if len(raw) > MAX_RAW_LENGTH:
        return
    proposals = parse_proposals(raw)
    assert len(proposals) == len(entries)
    for p, e in zip(proposals, entries):
        assert p.name == e["name"]
        assert p.explains == e["explains"]
        assert p.predicted_statement == e["predicted_statement"]


arbitrary_entry = st.dictionaries(
    keys=st.text(min_size=1, max_size=30),
    values=st.one_of(st.text(max_size=100), st.integers(), st.none(), st.booleans()),
    min_size=0,
    max_size=8,
)


@given(st.lists(arbitrary_entry, max_size=8))
@settings(max_examples=300)
def test_arbitrary_entries_either_parse_to_pure_strings_or_raise_cleanly(entries):
    """Entries may include extra keys (a 'check' or 'code' key with a
    string value, say), missing required keys, or wrong-typed values.
    Either the parser raises MalformedProposalError, or every returned
    proposal has exactly its three string fields and nothing executed."""
    raw = json.dumps(entries)
    if len(raw) > MAX_RAW_LENGTH:
        return
    try:
        proposals = parse_proposals(raw)
    except MalformedProposalError:
        return
    for p in proposals:
        assert dataclasses.asdict(p).keys() == {"name", "explains", "predicted_statement"}
        assert all(isinstance(v, str) for v in dataclasses.asdict(p).values())


def test_oversized_input_is_rejected_before_parsing():
    raw = json.dumps([{"name": "x", "explains": "y" * MAX_RAW_LENGTH, "predicted_statement": "z"}])
    assert len(raw) > MAX_RAW_LENGTH
    try:
        parse_proposals(raw)
        raise AssertionError("expected MalformedProposalError")
    except MalformedProposalError:
        pass
