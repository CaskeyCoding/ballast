"""EVAL-21: citation accuracy, the claim-level grounding metric.

Faithfulness is binary; these tests pin the graded behavior EVAL-21 exists for: an answer that
cites a chunk but makes unrelated claims is caught, and full support scores high.
"""

from __future__ import annotations

import json

import pytest

from ballast.core.config import ModelRegistry
from ballast.core.testing import FakeLLMClient
from ballast.eval.metrics.citation_accuracy import CitationAccuracy, citation_accuracy_score

CHUNKS = [
    "Index funds hold a broad basket of securities and charge low fees.",
    "Bonds pay fixed coupons and return principal at maturity.",
]


def test_full_support_scores_high() -> None:
    client = FakeLLMClient(
        [
            '{"claims": ["Index funds charge low fees.", "Bonds return principal at maturity."]}',
            '{"verdicts": ['
            '{"claim": "Index funds charge low fees.", "supporting_chunks": [1]}, '
            '{"claim": "Bonds return principal at maturity.", "supporting_chunks": [2]}'
            "]}",
        ]
    )
    result = citation_accuracy_score(
        client,
        "Index funds charge low fees. Bonds return principal at maturity.",
        CHUNKS,
        registry=ModelRegistry(),
    )
    assert result.support_precision == 1.0
    assert result.support_recall == 1.0
    assert result.n_claims == 2
    assert result.n_supported == 2
    assert result.n_chunks_used == 2
    assert len(result.verdicts) == 2


def test_unrelated_claims_are_caught() -> None:
    # The answer cites the index-fund chunk but makes claims it does not support.
    client = FakeLLMClient(
        [
            '{"claims": ["Bitcoin outperforms every asset class.", '
            '"Real estate always appreciates."]}',
            '{"verdicts": ['
            '{"claim": "Bitcoin outperforms every asset class.", "supporting_chunks": []}, '
            '{"claim": "Real estate always appreciates.", "supporting_chunks": []}'
            "]}",
        ]
    )
    result = citation_accuracy_score(
        client,
        "Bitcoin outperforms every asset class. Real estate always appreciates.",
        CHUNKS,
        registry=ModelRegistry(),
    )
    assert result.support_precision == 0.0
    assert result.n_supported == 0
    # The cited chunks back nothing, so the recall side catches the decorative citation too.
    assert result.support_recall == 0.0


def test_partial_support_reports_both_rates() -> None:
    client = FakeLLMClient(
        [
            '{"claims": ["c1", "c2", "c3"]}',
            '{"verdicts": ['
            '{"claim": "c1", "supporting_chunks": [1]}, '
            '{"claim": "c2", "supporting_chunks": [1]}, '
            '{"claim": "c3", "supporting_chunks": []}'
            "]}",
        ]
    )
    result = citation_accuracy_score(client, "a", CHUNKS, registry=ModelRegistry())
    assert result.support_precision == pytest.approx(2 / 3)
    assert result.support_recall == pytest.approx(0.5)  # chunk 2 cited but backs nothing


def test_no_claims_is_a_vacuous_pass_and_skips_the_judge() -> None:
    client = FakeLLMClient(['{"claims": []}'])
    result = citation_accuracy_score(
        client, "As an AI I have no opinion.", CHUNKS, registry=ModelRegistry()
    )
    assert result.support_precision == 1.0
    assert result.support_recall == 1.0
    assert result.n_claims == 0
    assert len(client.calls) == 1  # extraction only; no support judging without claims


def test_claims_with_zero_cited_chunks_score_zero_precision() -> None:
    client = FakeLLMClient(['{"claims": ["c1", "c2"]}'])
    result = citation_accuracy_score(client, "a", [], registry=ModelRegistry())
    assert result.support_precision == 0.0
    assert result.support_recall == 1.0  # vacuous: nothing cited, nothing wasted
    assert result.n_chunks_cited == 0
    assert len(client.calls) == 1  # no chunks, so no judge call is needed


def test_out_of_range_chunk_indices_are_ignored() -> None:
    client = FakeLLMClient(
        [
            '{"claims": ["c1"]}',
            '{"verdicts": [{"claim": "c1", "supporting_chunks": [2, 99]}]}',
        ]
    )
    result = citation_accuracy_score(client, "a", CHUNKS, registry=ModelRegistry())
    assert result.n_supported == 1  # index 2 is real, so the claim counts as supported
    assert result.n_chunks_used == 1  # the hallucinated index 99 is dropped
    assert result.support_recall == pytest.approx(0.5)


def test_duplicate_verdicts_cannot_push_precision_above_one() -> None:
    client = FakeLLMClient(
        [
            '{"claims": ["c1"]}',
            '{"verdicts": ['
            '{"claim": "c1", "supporting_chunks": [1]}, '
            '{"claim": "c1", "supporting_chunks": [2]}'
            "]}",
        ]
    )
    result = citation_accuracy_score(client, "a", CHUNKS, registry=ModelRegistry())
    assert result.support_precision == 1.0


def _score(claims: list[str], *verdicts: tuple[str, list[int]]) -> CitationAccuracy:
    judged = [{"claim": claim, "supporting_chunks": chunks} for claim, chunks in verdicts]
    client = FakeLLMClient([json.dumps({"claims": claims}), json.dumps({"verdicts": judged})])
    return citation_accuracy_score(client, "answer", CHUNKS, registry=ModelRegistry())


@pytest.mark.parametrize("second", [[("c2", [])], []], ids=["unsupported", "missing"])
def test_a_repeated_verdict_cannot_stand_in_for_another_claim(
    second: list[tuple[str, list[int]]],
) -> None:
    result = _score(["c1", "c2"], ("c1", [1]), ("c1", [2]), *second)
    assert (result.n_supported, result.n_claims) == (1, 2)
    assert result.support_precision == pytest.approx(0.5)
    assert result.support_recall == 1.0  # both chunks back the one supported claim
    assert [(v.claim, v.supporting_chunks) for v in result.verdicts] == [("c1", [1, 2]), ("c2", [])]


def test_a_verdict_for_an_invented_claim_counts_for_neither_rate() -> None:
    result = _score(["c1"], ("c1", []), ("invented", [1]))
    assert result.support_precision == 0.0
    assert result.support_recall == 0.0
    assert [v.claim for v in result.verdicts] == ["c1"]


def test_verdicts_match_by_claim_not_by_order_case_or_spacing() -> None:
    result = _score(
        ["Fees are low.", "Bonds mature."], ("bonds  MATURE.", [2]), ("Fees are low.", [])
    )
    assert [v.supporting_chunks for v in result.verdicts] == [[], [2]]
    assert result.support_precision == pytest.approx(0.5)


def test_a_claim_extracted_twice_is_counted_once() -> None:
    result = _score(["c1", "C1", "c2"], ("c1", [1]), ("c2", []))
    assert result.n_claims == 2
    assert result.support_precision == pytest.approx(0.5)
