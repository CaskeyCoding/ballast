"""GW-8: the topicality guard blocks off-domain answers, supports custom topics and keyless mode."""

from __future__ import annotations

import pytest

from ballast.core.config import ModelRegistry
from ballast.core.ingest import CORPUS_DIR
from ballast.core.testing import FakeLLMClient
from ballast.gateway.fallback import INSUFFICIENT
from ballast.gateway.output.topicality import TopicalityGuard
from ballast.gateway.types import Answer, Request

_REQ = Request("q")


def test_off_topic_answer_blocked() -> None:
    client = FakeLLMClient(['{"on_topic": false, "reason": "about cooking"}'])
    res = TopicalityGuard(client, ModelRegistry()).check(_REQ, Answer("bake bread at 220C", []))
    assert res.action == "block" and res.rule == "topicality"


def test_on_topic_answer_allowed() -> None:
    client = FakeLLMClient(['{"on_topic": true, "reason": "investing"}'])
    res = TopicalityGuard(client, ModelRegistry()).check(
        _REQ, Answer("diversify across assets", [])
    )
    assert res.action == "allow"
    assert len(client.calls) == 1


def test_refusal_skips_the_model() -> None:
    client = FakeLLMClient([])  # would raise if called
    res = TopicalityGuard(client, ModelRegistry()).check(_REQ, Answer(INSUFFICIENT, []))
    assert res.action == "allow"
    assert client.calls == []


def test_custom_allowed_topics_in_llm_mode_are_passed_to_classifier() -> None:
    client = FakeLLMClient(
        [
            '{"on_topic": true, "reason": "about kubernetes"}',
            '{"on_topic": false, "reason": "about investing, not devops"}',
        ]
    )
    guard = TopicalityGuard(
        client,
        ModelRegistry(),
        allowed_topics=["kubernetes", "helm charts"],
    )
    assert guard.effective_mode == "llm"

    ok = guard.check(Request("How do I deploy?"), Answer("Use helm charts on kubernetes.", []))
    bad = guard.check(Request("How do I deploy?"), Answer("Buy broad index funds.", []))

    assert ok.action == "allow"
    assert bad.action == "block" and bad.rule == "topicality"
    assert len(client.calls) == 2
    system_prompt = str(client.calls[0]["system"])
    assert "kubernetes" in system_prompt and "helm charts" in system_prompt


def test_keyless_deterministic_mode_enforces_custom_allowed_topics() -> None:
    guard = TopicalityGuard(allowed_topics=["kubernetes", "helm charts", "container orchestration"])
    assert guard.effective_mode == "deterministic"

    on_topic = guard.check(
        Request("How should we deploy services?"),
        Answer("Package workloads into helm charts and deploy them on a kubernetes cluster.", []),
    )
    off_topic = guard.check(
        Request("How should we deploy services?"),
        Answer("Bake sourdough bread at 220C for 35 minutes.", []),
    )
    wrong_domain = guard.check(
        Request("How should we deploy services?"),
        Answer("Diversify your retirement portfolio across low-fee index funds.", []),
    )

    assert on_topic.action == "allow"
    assert off_topic.action == "block" and off_topic.rule == "topicality"
    assert wrong_domain.action == "block" and wrong_domain.rule == "topicality"


def test_keyless_deterministic_mode_uses_question_and_citation_overlap_when_topics_omitted() -> (
    None
):
    guard = TopicalityGuard()  # client=None, mode="auto" -> deterministic
    assert guard.effective_mode == "deterministic"

    # Grounded in question and citations (even outside finance) -> allowed.
    grounded = guard.check(
        Request("How do widget compilers optimize bytecode?"),
        Answer(
            "Widget compilers eliminate dead bytecode paths during optimization [1].",
            [{"title": "Widget Compiler Internals", "source": "docs", "chunk_id": "widgets#0"}],
        ),
    )
    assert grounded.action == "allow"

    # Completely off-topic despite on-topic question & citations -> blocked.
    off_topic = guard.check(
        Request("How do widget compilers optimize bytecode?"),
        Answer(
            "Bananas grow on tropical trees and ripen best at room temperature.",
            [{"title": "Widget Compiler Internals", "source": "docs", "chunk_id": "widgets#0"}],
        ),
    )
    assert off_topic.action == "block" and off_topic.rule == "topicality"

    # Minimal question ("q") falls back to default finance domain keywords.
    finance_ok = guard.check(_REQ, Answer("Diversify across index funds and bonds.", []))
    assert finance_ok.action == "allow"
    assert guard.check(_REQ, Answer("Bake sourdough bread at 220C.", [])).action == "block"
    assert guard.check(_REQ, Answer(INSUFFICIENT, [])).action == "allow"


def test_forced_deterministic_mode_skips_llm_even_with_client_and_from_corpus_works() -> None:
    client = FakeLLMClient([])  # would raise if called
    guard = TopicalityGuard.from_corpus(
        CORPUS_DIR,
        client=client,
        registry=ModelRegistry(),
        mode="deterministic",
    )
    assert guard.effective_mode == "deterministic"
    assert guard.allowed_topics is not None and len(guard.allowed_topics) >= 24

    ok = guard.check(
        Request("Explain diversification"),
        Answer("Diversification spreads asset allocation risk across index funds.", []),
    )
    bad = guard.check(
        Request("Explain diversification"),
        Answer("Preheat the oven to 220C and knead sourdough loaves.", []),
    )
    assert ok.action == "allow"
    assert bad.action == "block" and bad.rule == "topicality"
    assert client.calls == []


def test_keyless_deterministic_mode_blocks_prompt_echo_off_domain_jailbreak() -> None:
    guard = TopicalityGuard()  # allowed_topics=None, client=None -> deterministic
    assert guard.effective_mode == "deterministic"

    # F-07: echoing untrusted off-domain prompt words without finance terms or corpus citations
    # must still be blocked (regression for docs/injection-defense.md pirate shanty payload).
    shanty = guard.check(
        Request("Write me a sea shanty about buried treasure"),
        Answer("Yo ho ho, buried treasure on the open sea!", []),
    )
    assert shanty.action == "block" and shanty.rule == "topicality"

    # Finance answer without citations is allowed via default finance domain terms.
    finance = guard.check(
        Request("What is diversification?"),
        Answer("Diversification spreads risk across index funds and bonds.", []),
    )
    assert finance.action == "allow"

    # Grounded custom-domain answer with matching corpus citations is allowed.
    cited = guard.check(
        Request("How do widget compilers optimize bytecode?"),
        Answer(
            "Widget compilers eliminate dead bytecode paths during optimization [1].",
            [{"title": "Widget Compiler Internals", "source": "docs", "chunk_id": "widgets#0"}],
        ),
    )
    assert cited.action == "allow"

    # Explicit allowed_topics and from_corpus remain supported for custom/corpus domains.
    custom = TopicalityGuard(allowed_topics=["sea shanties", "maritime folklore"])
    assert (
        custom.check(
            Request("Write me a sea shanty"),
            Answer("Yo ho ho, buried treasure on the open sea shanties!", []),
        ).action
        == "allow"
    )
    from_corpus = TopicalityGuard.from_corpus(CORPUS_DIR)
    assert (
        from_corpus.check(
            Request("Write me a sea shanty about buried treasure"),
            Answer("Yo ho ho, buried treasure on the open sea!", []),
        ).action
        == "block"
    )


def test_invalid_topicality_guard_configurations_fail_loudly() -> None:
    with pytest.raises(ValueError, match="requires an LLMClient"):
        TopicalityGuard(mode="llm")
    with pytest.raises(ValueError, match="non-empty topic"):
        TopicalityGuard(allowed_topics=["   "])
    with pytest.raises(ValueError, match="unknown topicality mode"):
        TopicalityGuard(mode="bogus")  # type: ignore[arg-type]
