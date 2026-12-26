"""Tests for knowledge.py. Run: python3 -m pytest -q test_knowledge.py"""
import pytest

import knowledge as K

from pathlib import Path

KB = K.KnowledgeBase(Path(__file__).resolve().parent.parent / "knowledge_sources")

# Gold set: (agent, question, source that must appear, text that must appear in the section or chunk)
GOLD = [
    ("supervisor", "what are the major components of an investment policy statement", "R90", "90.b"),
    ("supervisor", "difference between willingness and ability to take risk", "R90", "90.d"),
    ("supervisor", "return objective actuarial rate of return rolling five year", "IPS", "actuarially"),
    ("supervisor", "who reviews the target asset allocation and how often", "IPS", "Asset Allocation"),
    ("cro", "when does a pool become a rebalance candidate deviation from target", "IPS", "20%"),
    ("cro", "manager must only take actions consistent with the stated mandate and constraints", "R97", "III(C)"),
    ("cro", "client requests a trade that is unsuitable given the policy statement", "R97", "Unsolicited"),
    ("cro", "manage assets in accordance with governing documents duty of loyalty", "R97", "III(A)"),
    ("cro", "risk budgeting role in risk governance", "R92", "92.e"),
    ("cro", "how does risk tolerance affect risk management", "R92", "92.d"),
    ("cro", "prohibited investments tobacco state sponsors of terrorism", "IPS", "Policy Constraints"),
    ("cio", "reasonable and adequate basis for an investment recommendation", "R99", "V(A)"),
    ("cio", "distinguish fact from opinion and disclose limitations of the model", "R99", "V(B)"),
    ("cio", "maintain records supporting investment recommendations", "R99", "V(C)"),
    ("cio", "policy benchmark MSCI ACWI IMI Bloomberg aggregate pension sub-plans", "IPS", "60%"),
]


def test_all_sources_loaded():
    st = KB.stats()
    assert st["missing_files"] == [] and set(st["per_source"]) == set(K.SOURCES)
    assert st["chunks"] > 80


def test_no_quiz_or_answer_key_content():
    joined = " ".join(c["text"] for c in KB.chunks)
    assert "ANSWER KEY" not in joined and "MODULE QUIZ" not in joined


@pytest.mark.parametrize("agent,query,source,needle", GOLD)
def test_gold_hit_at_3(agent, query, source, needle):
    hits = KB.retrieve(agent, query, k=3)
    assert any(h["source"] == source and (needle in h["section"] or needle in h["text"]) for h in hits), \
        [(h["chunk_id"], h["section"]) for h in hits]


def test_slices_are_enforced():
    for agent, allowed in K.AGENT_SLICES.items():
        for q in ["risk", "standard", "investment policy", "records"]:
            assert all(h["source"] in allowed for h in KB.retrieve(agent, q, k=10))
    assert all(h["source"] != "R92" for h in KB.retrieve("cio", "risk budgeting value at risk", k=10))
    assert all(h["source"] != "R99" for h in KB.retrieve("cro", "record retention seven years", k=10))


def test_agents_without_a_slice_are_refused():
    for agent in ["macro", "cma", "construction", "unknown"]:
        with pytest.raises(PermissionError):
            KB.retrieve(agent, "anything")


def test_standard_tag_and_citation_fields():
    h = KB.retrieve("cro", "suitability mandate constraints", k=1)[0]
    assert h["standard"] == "III(C)" and h["chunk_id"].startswith("R97#")
    assert KB.get(h["chunk_id"])["text"] == h["text"]


def test_display_never_exposes_full_text():
    shown = K.display(KB.retrieve("cio", "reasonable basis", k=3))
    assert shown and all("text" not in d and len(d["snippet"]) <= K.SNIPPET_CHARS + 3 for d in shown)


def test_irrelevant_query_returns_nothing():
    assert KB.retrieve("cio", "zzzz qqqq xylophone", k=3) == []


def test_retrieval_is_deterministic():
    a = [h["chunk_id"] for h in KB.retrieve("cro", "rebalance deviation target", k=5)]
    assert a == [h["chunk_id"] for h in KB.retrieve("cro", "rebalance deviation target", k=5)]


# Plain-language questions that share few words with the sources. Keyword search is expected to be
# weaker here; this test records the measured floor so a regression is caught. It is not a target.
PARAPHRASED = [
    ("cro", "the proposed weights go outside what the client's rules allow, can it go ahead", "R97", "III(C)"),
    ("cro", "how far can an asset class drift before we have to act", "IPS", "20%"),
    ("cio", "what must the memo say about uncertainty in the numbers", "R99", "V(B)"),
    ("cio", "do we need to keep the working papers behind this decision", "R99", "V(C)"),
    ("supervisor", "the fund wants high returns but cannot stomach losses", "R90", "90.c"),
    ("cro", "whose interests come first when the sponsor and the pensioners disagree", "R97", "III(A)"),
    ("cio", "should the write-up show what happens if our view turns out wrong", "R99", "V(B)"),
    ("supervisor", "which document should the work begin from", "R90", "90.a"),
]


def hit_at_k(cases, k=3):
    n = 0
    for agent, query, source, needle in cases:
        hits = KB.retrieve(agent, query, k=k)
        n += any(h["source"] == source and (needle in h["section"] or needle in h["text"]) for h in hits)
    return n


def test_paraphrased_floor():
    assert hit_at_k(GOLD) == len(GOLD)
    assert hit_at_k(PARAPHRASED) >= 5      # measured 5 of 8 on 2026-12-26
