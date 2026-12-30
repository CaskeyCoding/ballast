"""Offline contract, builder, privacy, CLI, and real-pipeline guide export tests."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from ballast.eval.guide_export import (
    GuideExportError,
    build_demo_example,
    build_guide_export,
    build_run_summary,
    corpus_only_digest,
    main,
    resolve_public_chunks,
    validate_envelope,
    validate_semantics,
    write_guide_export,
)
from ballast.eval.guide_models import EnvelopeModel
from ballast.gateway.gateway import GatewayResponse
from ballast.gateway.types import Answer

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests/fixtures/guide_export_v1"
SCHEMA_INVALID = sorted((FIXTURES / "schema_invalid").glob("*.json"))
SEMANTIC_INVALID = sorted((FIXTURES / "semantic_invalid").glob("*.json"))
SAMPLE_PATH = REPO_ROOT / "docs/schemas/guide-export.sample.json"
REGRESSION_PATH = FIXTURES / "regression_original_sample.json"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@pytest.fixture(scope="module")
def sample_doc() -> dict[str, Any]:
    return _json(SAMPLE_PATH)


@pytest.fixture(scope="module")
def offline_examples() -> list[dict[str, Any]]:
    from ballast.eval.guide_export import run_offline_guide_demo_examples

    return run_offline_guide_demo_examples()


def _cases() -> list[dict[str, Any]]:
    return [
        {
            "id": "live-q-001",
            "category": "answerable",
            "should_decline": False,
            "refused": False,
            "faithfulness": 0.9,
            "relevancy": 1.0,
            "context_precision": 0.8,
            "context_recall": 1.0,
            "latency_s": 1.0,
            "cost_usd": 0.002,
            "failed": False,
        },
        {
            "id": "live-q-002",
            "category": "answerable",
            "should_decline": False,
            "refused": False,
            "faithfulness": 1.0,
            "relevancy": 1.0,
            "context_precision": 1.0,
            "context_recall": 1.0,
            "latency_s": 2.0,
            "cost_usd": 0.003,
            "failed": False,
        },
    ]


def _live_row(
    *, cache_enabled: bool | None = False, cached_replies: int | None = 0
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "schema_version": 2,
        "provider": "anthropic",
        "models": {
            "generation": "generation-live-model",
            "judge": "judge-live-model",
            "grader": "grader-live-model",
        },
        "behavior_fingerprint": "f" * 64,
        "retrieval": "vector",
        "embedder": "hashing",
        "vector_store": "memory",
        "query_transform": "none",
        "rerank": False,
        "max_retries": 2,
        "context_budget_tokens": 6000,
        "retrieval_budget_tokens": 550,
        "pre_hooks": ["size", "pii", "injection"],
        "post_hooks": ["schema"],
    }
    if cache_enabled is not None:
        row["eval_cache_enabled"] = cache_enabled
    if cached_replies is not None:
        row["cached_replies"] = cached_replies
    return row


def _build_live_run(
    run_id: str,
    golden_path: Path,
    *,
    synthetic: bool = False,
    row: dict[str, Any] | None = None,
    measured_at: str = "2026-12-30T20:00:00Z",
) -> dict[str, Any]:
    return build_run_summary(
        row or _live_row(),
        run_id=run_id,
        corpus_root=REPO_ROOT,
        synthetic=synthetic,
        evidence_kind="offline_fake_llm" if synthetic else "live_paid_eval",
        per_case=_cases(),
        measured_at=measured_at,
        golden_path=golden_path,
        thresholds={"hallucination_rate_max": 0.05},
    )


def test_frozen_fixture_integrity_and_manifest_file_lists() -> None:
    assert len(SCHEMA_INVALID) == 19
    assert len(SEMANTIC_INVALID) == 17
    pins = {
        REPO_ROOT / "docs/schemas/guide-export-v1.schema.json": (
            "e25bd3fb076da7e16bc4f1f0d8b5a1844666b89af528e9837d694cc386823881"
        ),
        SAMPLE_PATH: "78dd002552c47151795b6c65449c1f8c5a7b6418a72c040df4ed7c3216e1f08e",
        REGRESSION_PATH: "a5f5e363f474d9ba863ac95de34fe41024ca4a0d76ec49b4193d1eb982e453ba",
    }
    for path, expected in pins.items():
        assert _lf_sha256(path) == expected
    for name, paths in (
        ("schema_invalid_manifest.json", SCHEMA_INVALID),
        ("semantic_invalid_manifest.json", SEMANTIC_INVALID),
    ):
        manifest = _json(FIXTURES / name)
        assert manifest["count"] == len(paths)
        assert sorted(entry["file"] for entry in manifest["fixtures"]) == [
            path.name for path in paths
        ]


def test_real_chunker_resolves_frozen_sample_citation(sample_doc: dict[str, Any]) -> None:
    chunks = resolve_public_chunks(REPO_ROOT)
    assert "diversification#0" in chunks
    citation = sample_doc["examples"][0]["citations"][0]
    chunk = chunks["diversification#0"]
    assert citation["chunk_id"] == "diversification#0"
    assert citation["title"] == chunk["title"]
    assert citation["source"] == chunk["source"]
    assert citation["url"] == chunk["url"]
    assert citation["source_doc"] == chunk["source_doc"] == "corpus/diversification.md"
    assert " ".join(citation["excerpt"].split()) in " ".join(chunk["text"].split())


def test_corrected_sample_passes_model_and_semantics(sample_doc: dict[str, Any]) -> None:
    EnvelopeModel.model_validate(sample_doc)
    assert validate_semantics(sample_doc, corpus_root=REPO_ROOT) == []
    assert validate_envelope(sample_doc, corpus_root=REPO_ROOT) is not None


@pytest.mark.parametrize("path", SCHEMA_INVALID, ids=lambda path: path.name)
def test_schema_invalid_fixtures_fail_pydantic_and_envelope(path: Path) -> None:
    doc = _json(path)
    with pytest.raises(ValueError):
        EnvelopeModel.model_validate(doc)
    with pytest.raises(ValueError):
        validate_envelope(doc, corpus_root=REPO_ROOT)


@pytest.mark.parametrize("path", SEMANTIC_INVALID, ids=lambda path: path.name)
def test_semantic_invalid_fixtures_match_frozen_codes(path: Path) -> None:
    doc = _json(path)
    EnvelopeModel.model_validate(doc)
    issues = validate_semantics(doc, corpus_root=REPO_ROOT)
    manifest = _json(FIXTURES / "semantic_invalid_manifest.json")
    entry = next(item for item in manifest["fixtures"] if item["file"] == path.name)
    assert sorted({issue["code"] for issue in issues}) == sorted(set(entry["semantic_codes"]))
    with pytest.raises(GuideExportError):
        validate_envelope(doc, corpus_root=REPO_ROOT)


def test_original_regression_sample_fails_expected_semantic_layers() -> None:
    doc = _json(REGRESSION_PATH)
    EnvelopeModel.model_validate(doc)
    codes = {issue["code"] for issue in validate_semantics(doc, corpus_root=REPO_ROOT)}
    assert {"run_units_key_mismatch", "paired_ci_invalid_sample", "chunk_unresolved"} <= codes
    with pytest.raises(GuideExportError):
        validate_envelope(doc, corpus_root=REPO_ROOT)


def test_clean_live_builder_and_comparison_derive_true_flags(
    tmp_path: Path, sample_doc: dict[str, Any]
) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text('{"id":"live-q-001"}\n{"id":"live-q-002"}\n', encoding="utf-8")
    baseline = _build_live_run("live-a", golden)
    candidate = _build_live_run("live-b", golden, measured_at="2026-12-30T20:30:00Z")
    assert baseline["verified_live"] is True
    assert candidate["verified_live"] is True
    envelope = build_guide_export(
        corpus_root=REPO_ROOT,
        examples=sample_doc["examples"],
        runs=[baseline, candidate],
        attestations={"live-a": "maintainer-review:positive-vector"},
        behavior_fingerprint="f" * 64,
    )
    assert envelope["runs"][0]["verified_live"] is True
    assert envelope["runs"][0]["maintainer_attested"] is True
    assert envelope["runs"][1]["maintainer_attested"] is False
    assert envelope["comparisons"][0]["verified_comparison"] is True
    assert envelope["comparisons"][0]["matched_inputs"]["caveats"] == []
    assert validate_semantics(envelope, corpus_root=REPO_ROOT) == []
    digest = corpus_only_digest(REPO_ROOT)
    assert envelope["provenance"]["corpus"]["corpus_sha256"] == digest
    assert envelope["runs"][0]["input_ref"]["corpus_sha256"] == digest
    assert digest != envelope["provenance"]["behavior_fingerprint"]


def test_synthetic_and_cached_runs_fail_closed(tmp_path: Path, sample_doc: dict[str, Any]) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text('{"id":"live-q-001"}\n', encoding="utf-8")
    synthetic = _build_live_run("synthetic-a", golden, synthetic=True)
    cached = _build_live_run(
        "cached-a", golden, row=_live_row(cache_enabled=True, cached_replies=3)
    )
    unknown_cache = _build_live_run(
        "unknown-cache-a", golden, row=_live_row(cache_enabled=True, cached_replies=None)
    )
    legacy_cache = _build_live_run(
        "legacy-cache-a", golden, row=_live_row(cache_enabled=None, cached_replies=None)
    )
    assert synthetic["verified_live"] is False
    assert cached["verified_live"] is False
    assert unknown_cache["verified_live"] is False
    assert legacy_cache["verified_live"] is False
    envelope = build_guide_export(
        corpus_root=REPO_ROOT,
        examples=sample_doc["examples"],
        runs=[synthetic, cached, unknown_cache, legacy_cache],
        comparisons=[],
    )
    assert validate_semantics(envelope, corpus_root=REPO_ROOT) == []
    assert all(run["verified_live"] is False for run in envelope["runs"])


def test_attestations_require_existing_run_id(sample_doc: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="unknown run_id"):
        build_guide_export(
            corpus_root=REPO_ROOT,
            examples=sample_doc["examples"],
            runs=[],
            comparisons=[],
            attestations={"missing-run": "review-reference"},
        )


def test_builder_rejects_smuggled_verification_fields(tmp_path: Path) -> None:
    for key in ("verified_live", "verified_comparison", "content_sha256"):
        with pytest.raises(ValueError, match="caller-supplied verification fields"):
            build_run_summary(
                {key: True},
                run_id="invalid-evidence",
                corpus_root=REPO_ROOT,
                synthetic=True,
                per_case=_cases(),
                golden_records=[{"id": "live-q-001"}],
            )
    with pytest.raises(ValueError, match="synthetic evidence"):
        build_run_summary(
            {},
            run_id="contradictory-evidence",
            corpus_root=REPO_ROOT,
            synthetic=True,
            evidence_kind="live_paid_eval",
            per_case=_cases(),
        )


def test_legacy_metrics_latency_units_and_judge_fallback(tmp_path: Path) -> None:
    legacy = build_run_summary(
        {
            "metrics": {
                "failed_cases": 0.0,
                "p50_latency_s": 1.25,
                "p95_latency_s": 2.5,
                "mean_cost_usd": 0.01,
                "total_cost_usd": 0.02,
            },
            "intervals": {},
        },
        run_id="legacy-v1",
        corpus_root=REPO_ROOT,
        synthetic=True,
        case_ids=["legacy-q-001"],
        golden_records=[{"id": "legacy-q-001"}],
    )
    assert legacy["metrics"]["latency_p50_ms"] == 1250.0
    assert legacy["metrics"]["latency_p95_ms"] == 2500.0
    assert legacy["has_per_case"] is False
    assert set(legacy["units"]) == set(legacy["metrics"])

    row = _live_row()
    row["models"] = {"generation": "generation-model", "grader": "grader-fallback"}
    run = build_run_summary(
        row,
        run_id="judge-fallback",
        corpus_root=REPO_ROOT,
        synthetic=True,
        per_case=_cases(),
        golden_records=[{"id": "live-q-001"}],
        thresholds={},
    )
    assert run["judge_model"] == "grader-fallback"
    row["judge_model"] = "top-level-judge"
    row["models"]["judge"] = "role-judge"
    run = build_run_summary(
        row,
        run_id="judge-top-level",
        corpus_root=REPO_ROOT,
        synthetic=True,
        per_case=_cases(),
        golden_records=[{"id": "live-q-001"}],
        thresholds={},
    )
    assert run["judge_model"] == "top-level-judge"


def test_unmeasured_optional_metrics_are_omitted(tmp_path: Path) -> None:
    row = _live_row()
    run = build_run_summary(
        row,
        run_id="unmeasured-optionals",
        corpus_root=REPO_ROOT,
        synthetic=True,
        per_case=_cases(),
        golden_records=[{"id": "live-q-001"}],
        thresholds={},
    )
    for key in (
        "judge_agreement",
        "citation_support_precision_mean",
        "citation_support_recall_mean",
    ):
        assert key not in run["metrics"]
        assert key not in run["units"]
    assert set(run["units"]) == set(run["metrics"])


def test_offline_demo_real_pipeline_and_envelope(
    offline_examples: list[dict[str, Any]],
) -> None:
    by_id = {example["scenario_id"]: example for example in offline_examples}
    assert set(by_id) == {"block", "unsupported", "cited", "self_heal"}
    assert by_id["block"]["outcome"] == "block"
    assert by_id["block"]["blocked"] is True
    assert by_id["unsupported"]["outcome"] == "refusal"
    assert by_id["unsupported"]["blocked"] is False
    assert by_id["cited"]["outcome"] == "answer"
    assert by_id["cited"]["citations"]
    assert by_id["self_heal"]["is_extra"] is True
    assert by_id["self_heal"]["outcome"] == "answer"
    assert by_id["self_heal"]["rewrites"] >= 1
    for example in offline_examples:
        assert example["synthetic"] is True
        assert example["evidence_kind"] == "offline_fake_llm"
        assert example["latency_ms"] is None
        assert example["cost_usd"] is None
        for citation in example["citations"]:
            chunk = resolve_public_chunks(REPO_ROOT)[citation["chunk_id"]]
            assert " ".join(citation["excerpt"].split()) in " ".join(chunk["text"].split())
            assert citation["excerpt_verified"] is True
    envelope = build_guide_export(corpus_root=REPO_ROOT, examples=offline_examples)
    assert validate_semantics(envelope, corpus_root=REPO_ROOT) == []
    validate_envelope(envelope, corpus_root=REPO_ROOT)


@pytest.mark.parametrize(
    ("chunk_id", "excerpt"),
    [("missing#0", "anything"), ("diversification#0", "fabricated excerpt not in the chunk")],
)
def test_unverified_citations_fail_closed(chunk_id: str, excerpt: str) -> None:
    response = GatewayResponse(
        Answer(
            text="A proposed answer",
            citations=[
                {
                    "chunk_id": chunk_id,
                    "title": "fabricated",
                    "source": "fabricated",
                    "url": "https://example.com/source",
                    "excerpt": excerpt,
                }
            ],
        ),
        blocked=False,
    )
    with pytest.raises(GuideExportError):
        build_demo_example(
            response,
            scenario_id="cited",
            label="invalid citation",
            question="Question",
            path_nodes=[],
            corpus_root=REPO_ROOT,
            provider="offline-fake",
            models={"generation": "fake-model"},
            config={},
            synthetic=True,
            evidence_kind="offline_fake_llm",
        )


def test_failed_write_preserves_existing_target(sample_doc: dict[str, Any], tmp_path: Path) -> None:
    tampered = copy.deepcopy(sample_doc)
    tampered["examples"][0]["answer_text"] = "C:\\Users\\private\\secret"
    target = tmp_path / "guide.json"
    target.write_bytes(b"sentinel content\n")
    with pytest.raises(ValueError):
        write_guide_export(target, tampered, corpus_root=REPO_ROOT)
    assert target.read_bytes() == b"sentinel content\n"
    absent = tmp_path / "absent.json"
    with pytest.raises(ValueError):
        write_guide_export(absent, tampered, corpus_root=REPO_ROOT)
    assert not absent.exists()


def test_valid_write_and_model_input_round_trip(sample_doc: dict[str, Any], tmp_path: Path) -> None:
    for name, envelope in (
        ("dict.json", sample_doc),
        ("model.json", EnvelopeModel.model_validate(sample_doc)),
    ):
        target = tmp_path / name
        assert write_guide_export(target, envelope, corpus_root=REPO_ROOT) == target
        assert b"\r\n" not in target.read_bytes()
        validate_envelope(_json(target), corpus_root=REPO_ROOT)


def test_validate_cli_exit_codes(tmp_path: Path) -> None:
    assert main(["--validate", str(SAMPLE_PATH), "--corpus-root", str(REPO_ROOT)]) == 0
    assert main(["--validate", str(SCHEMA_INVALID[0]), "--corpus-root", str(REPO_ROOT)]) == 1
    assert main(["--validate", str(REGRESSION_PATH), "--corpus-root", str(REPO_ROOT)]) == 1
    malformed = tmp_path / "malformed.json"
    malformed.write_text("not json", encoding="utf-8")
    assert main(["--validate", str(malformed)]) == 2


def test_offline_demo_cli_writes_valid_envelope(tmp_path: Path) -> None:
    target = tmp_path / "offline-guide.json"
    assert (
        main(
            [
                "--offline-demo",
                "--out",
                str(target),
                "--corpus-root",
                str(REPO_ROOT),
            ]
        )
        == 0
    )
    validate_envelope(_json(target), corpus_root=REPO_ROOT)


def test_cli_unknown_attestation_exits_two(
    sample_doc: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "ballast.eval.guide_export.run_offline_guide_demo_examples",
        lambda *, corpus_dir: sample_doc["examples"],
    )
    assert main(["--offline-demo", "--attest", "missing-run=review-reference"]) == 2
