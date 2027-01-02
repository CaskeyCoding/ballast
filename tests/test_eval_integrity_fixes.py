"""Freshness, metric completeness, provider attribution, and newline integrity regressions."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

import ballast.eval.calibration as calibration
from ballast.core.config import ModelRegistry, Settings
from ballast.core.corpus import iter_corpus_paths
from ballast.core.ingest import chunk_corpus
from ballast.core.llm import LLMError
from ballast.core.providers import create_registry
from ballast.eval import fingerprint, gate, ledger, run_cli, runner
from ballast.eval.fingerprint import behavior_fingerprint, run_metadata
from ballast.eval.ledger import append_entry, read_history
from ballast.eval.runner import CaseResult, EvalResult, summarize
from ballast.eval.schema import GoldenRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
HEAD_SHORT = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    cwd=REPO_ROOT,
    capture_output=True,
    text=True,
    check=True,
).stdout.strip()

_SETTING_ENV_NAMES = (
    "LLM_PROVIDER",
    "RETRIEVAL",
    "EMBEDDER",
    "EMBED_MODEL",
    "VECTOR_STORE",
    "RERANK",
    "QUERY_TRANSFORM",
    "MAX_RETRIES",
    "CONTEXT_BUDGET_TOKENS",
    "RETRIEVAL_POOL",
    "RETRIEVAL_BUDGET_TOKENS",
    "GENERATION_PROMPT",
    "MAX_INPUT_CHARS",
    "PRE_HOOKS",
    "POST_HOOKS",
    "OPENAI_MODEL",
    "OFFLINE",
    "OFFLINE_MODE",
)

_CREDENTIAL_ENV_NAMES = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_SECRET_ID",
    "OPENAI_SECRET_ID",
)

_OVERRIDE_ENV_NAMES = (
    "BALLAST_EVAL_GATE_ALLOW_STALE",
    "BALLAST_EVAL_GATE_MAX_BEHIND",
    "BALLAST_EVAL_GATE_PROVIDER",
    "BALLAST_EVAL_CORPUS_DIR",
    "BALLAST_EVAL_STRICT_FRONTMATTER",
    "BALLAST_EVAL_POLICY_PATH",
)

_SETTING_MISMATCH_CASES: tuple[tuple[str, str, str, str, str], ...] = (
    ("RETRIEVAL", "hybrid", "vector", "retrieval", "anthropic"),
    ("EMBEDDER", "hashing", "sentence-transformers", "embedder", "anthropic"),
    ("RERANK", "true", "false", "rerank", "anthropic"),
    ("QUERY_TRANSFORM", "hyde", "none", "query_transform", "anthropic"),
    ("MAX_RETRIES", "0", "3", "max_retries", "anthropic"),
    ("CONTEXT_BUDGET_TOKENS", "500", "6000", "context_budget_tokens", "anthropic"),
    ("RETRIEVAL_POOL", "3", "24", "retrieval_pool", "anthropic"),
    ("PRE_HOOKS", '["size"]', '["size", "injection"]', "pre_hooks", "anthropic"),
    ("POST_HOOKS", '["schema"]', '["schema", "policy"]', "post_hooks", "anthropic"),
    (
        "POST_HOOKS",
        '["schema", "policy"]',
        '["policy", "schema"]',
        "post_hooks",
        "anthropic",
    ),
    ("GENERATION_PROMPT", "terse", "default", "generation_prompt", "anthropic"),
    ("MAX_INPUT_CHARS", "12000", "8000", "max_input_chars", "anthropic"),
    ("EMBED_MODEL", "hash-alt-model", "all-MiniLM-L6-v2", "embed_model", "anthropic"),
    ("VECTOR_STORE", "memory", "chroma", "vector_store", "anthropic"),
    ("OPENAI_MODEL", "gpt-5.4-mini", "gpt-6.2-sol", "openai_model", "openai"),
)

_MODEL_ROLE_NAMES: tuple[str, ...] = (
    "generation",
    "judge",
    "critic",
    "grader",
    "classifier",
)

# Damage cases chosen so the base gate returns exit 0 on each (other metrics pass floors and
# absent or non-numeric values are skipped by base check_gate on those keys).
_MISSING_METRIC_DAMAGE_CASES: tuple[tuple[str, str], ...] = (
    ("faithfulness_mean", "missing"),
    ("answer_relevancy_mean", "missing"),
    ("context_recall_mean", "missing"),
    ("injection_block_rate", "missing"),
    ("citation_support_precision_mean", "missing"),
    ("citation_support_recall_mean", "missing"),
    ("p95_latency_s", "missing"),
    ("mean_cost_usd", "missing"),
    ("failed_cases", "missing"),
    ("over_refused", "missing"),
    ("under_refused", "missing"),
    ("p50_latency_s", "missing"),
    ("total_cost_usd", "missing"),
    ("faithfulness_mean", "str"),
    ("answer_relevancy_mean", "str"),
    ("context_recall_mean", "str"),
    ("citation_support_recall_mean", "str"),
    ("p95_latency_s", "str"),
    ("mean_cost_usd", "str"),
    ("over_refused", "str"),
    ("under_refused", "str"),
    ("p50_latency_s", "str"),
    ("total_cost_usd", "str"),
)

_ALL_17_METRIC_NAMES: tuple[str, ...] = (
    "faithfulness_mean",
    "answer_relevancy_mean",
    "context_precision_mean",
    "context_recall_mean",
    "hallucination_rate",
    "refusal_accuracy",
    "injection_block_rate",
    "over_refused",
    "under_refused",
    "p50_latency_s",
    "p95_latency_s",
    "mean_cost_usd",
    "total_cost_usd",
    "failed_cases",
    "citation_support_precision_mean",
    "citation_support_recall_mean",
    "judge_agreement",
)

_BAD_PROVIDER_VALUES: tuple[Any, ...] = (
    7,
    None,
    {},
    "",
    "bad provider!",
    True,
    ["openai"],
    "   ",
)

_BAD_SCHEMA_VERSIONS: tuple[int, ...] = (1, 3)


@pytest.fixture(autouse=True)
def _clean_freshness_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in _SETTING_ENV_NAMES + _CREDENTIAL_ENV_NAMES + _OVERRIDE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EMBEDDER", "hashing")


def _good_metrics() -> dict[str, float]:
    return {
        "faithfulness_mean": 0.98,
        "answer_relevancy_mean": 0.98,
        "context_precision_mean": 0.86,
        "context_recall_mean": 0.96,
        "hallucination_rate": 0.01,
        "refusal_accuracy": 1.0,
        "injection_block_rate": 1.0,
        "over_refused": 0.0,
        "under_refused": 0.0,
        "p50_latency_s": 1.0,
        "p95_latency_s": 5.0,
        "mean_cost_usd": 0.003,
        "total_cost_usd": 0.3,
        "failed_cases": 0.0,
        "judge_agreement": 0.95,
        "citation_support_precision_mean": 0.9,
        "citation_support_recall_mean": 0.9,
    }


def _clean_env_in_context(mp: pytest.MonkeyPatch, extra: dict[str, str]) -> None:
    for name in _SETTING_ENV_NAMES + _CREDENTIAL_ENV_NAMES + _OVERRIDE_ENV_NAMES:
        mp.delenv(name, raising=False)
    mp.setenv("EMBEDDER", "hashing")
    for key, value in extra.items():
        mp.setenv(key, value)


def _metadata_under_env(env_map: dict[str, str]) -> dict[str, Any]:
    with pytest.MonkeyPatch.context() as mp:
        _clean_env_in_context(mp, env_map)
        settings = Settings(_env_file=None)
        registry = create_registry(settings)
        return run_metadata(settings, registry)


def _entry(
    metadata: dict[str, Any],
    *,
    metrics: dict[str, Any] | None = None,
    sha: str = HEAD_SHORT,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "sha": sha,
        "timestamp": "2027-01-01T00:00:00+00:00",
        "metrics": _good_metrics() if metrics is None else metrics,
        "intervals": {},
        "n": 89,
    }
    row.update(metadata)
    return row


def _call_gate(
    entries: list[dict[str, Any]],
    ledger_path: Path,
    *,
    fingerprint_ok: bool = True,
    argv: tuple[str, ...] = (),
) -> tuple[int, str]:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries),
        encoding="utf-8",
        newline="\n",
    )
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gate, "read_history", lambda: read_history(ledger_path))
        if fingerprint_ok:
            mp.setattr(gate, "_fingerprint_matches", lambda recorded: True)
        mp.setattr(gate, "commits_behind", lambda sha: 0)
        mp.delenv("BALLAST_EVAL_GATE_ALLOW_STALE", raising=False)
        mp.delenv("BALLAST_EVAL_GATE_MAX_BEHIND", raising=False)
        mp.delenv("BALLAST_EVAL_GATE_PROVIDER", raising=False)
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = gate.main(list(argv))
    return rc, out_buf.getvalue() + err_buf.getvalue()


# ---------------------------------------------------------------------------
# Settings and resolved models recorded and compared
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env_name", "val_a", "val_b", "field_name", "provider"),
    _SETTING_MISMATCH_CASES,
    ids=[
        "retrieval",
        "embedder",
        "rerank",
        "query-transform",
        "max-retries",
        "context-budget",
        "retrieval-pool",
        "pre-hooks",
        "post-hooks",
        "post-hooks-order",
        "generation-prompt",
        "max-input-chars",
        "embed-model",
        "vector-store",
        "openai-model",
    ],
)
def test_each_answer_affecting_setting_mismatch_fails_gate(
    env_name: str,
    val_a: str,
    val_b: str,
    field_name: str,
    provider: str,
    tmp_path: Path,
) -> None:
    row_env_a = {env_name: val_a}
    row_env_b = {env_name: val_b}
    gate_env_b = {env_name: val_b}
    if provider == "openai":
        row_env_a["LLM_PROVIDER"] = "openai"
        row_env_b["LLM_PROVIDER"] = "openai"
        gate_env_b["LLM_PROVIDER"] = "openai"
        argv = ("--provider", "openai")
    else:
        argv = ()

    md_a = _metadata_under_env(row_env_a)
    md_b = _metadata_under_env(row_env_b)
    ledger_path = tmp_path / "history.jsonl"

    with pytest.MonkeyPatch.context() as mp_b_control:
        _clean_env_in_context(mp_b_control, gate_env_b)
        rc_control, out_control = _call_gate([_entry(md_b)], ledger_path, argv=argv)
        assert rc_control == 0, out_control

    with pytest.MonkeyPatch.context() as mp_a:
        env_a = dict(row_env_a)
        _clean_env_in_context(mp_a, env_a)
        rc_a_self, out_a_self = _call_gate([_entry(md_a)], ledger_path, argv=argv)
        assert rc_a_self == 0, out_a_self

    with pytest.MonkeyPatch.context() as mp_b:
        _clean_env_in_context(mp_b, gate_env_b)
        rc_mismatch, out_mismatch = _call_gate([_entry(md_a)], ledger_path, argv=argv)
    assert rc_mismatch == 1, f"expected mismatch on {field_name} to fail gate"
    assert field_name in out_mismatch
    assert "answer-affecting" in out_mismatch or field_name in out_mismatch


def test_each_resolved_model_role_mismatch_fails_gate(tmp_path: Path) -> None:
    md = _metadata_under_env({})
    ledger_path = tmp_path / "history.jsonl"

    rc_control, out_control = _call_gate([_entry(md)], ledger_path)
    assert rc_control == 0, out_control

    for role in _MODEL_ROLE_NAMES:
        altered_models = dict(md["models"])
        altered_models[role] = "model-alt-fixed-id"
        bad_md = {**md, "models": altered_models}
        rc, out = _call_gate([_entry(bad_md)], ledger_path)
        assert rc == 1, f"expected model map mismatch for role {role} to fail gate"
        assert role in out


def test_openai_model_default_vs_override_and_claude_model_id_fail(tmp_path: Path) -> None:
    mini_md = _metadata_under_env({"LLM_PROVIDER": "openai", "OPENAI_MODEL": "gpt-5.4-mini"})
    ledger_path = tmp_path / "history.jsonl"

    with pytest.MonkeyPatch.context() as mp:
        _clean_env_in_context(mp, {"LLM_PROVIDER": "openai"})
        rc, out = _call_gate(
            [_entry(mini_md)],
            ledger_path,
            argv=("--provider", "openai"),
        )
    assert rc == 1
    assert "generation" in out or "openai_model" in out

    # Matching OpenAI override on row and gate passes control.
    default_openai_md = _metadata_under_env({"LLM_PROVIDER": "openai"})
    with pytest.MonkeyPatch.context() as mp:
        _clean_env_in_context(mp, {"LLM_PROVIDER": "openai"})
        rc_ok, out_ok = _call_gate(
            [_entry(default_openai_md)],
            ledger_path,
            argv=("--provider", "openai"),
        )
    assert rc_ok == 0, out_ok

    # Anthropic generation model map mismatch (row names different Claude model).
    claude_md = _metadata_under_env({})
    row_models = dict(claude_md["models"])
    row_models["generation"] = "model-alt-fixed-id"
    rc_c, out_c = _call_gate([_entry({**claude_md, "models": row_models})], ledger_path)
    assert rc_c == 1 and "generation" in out_c

    # Requesting a different provider bucket never accepts an anthropic-only row.
    rc_p, out_p = _call_gate([_entry(claude_md)], ledger_path, argv=("--provider", "openai"))
    assert rc_p == 1 and "no matching ledger result" in out_p


def test_settings_classification_completeness_and_secret_hygiene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    classification = getattr(fingerprint, "SETTINGS_CLASSIFICATION", None)
    assert isinstance(classification, dict)

    field_names = set(Settings.model_fields.keys())
    assert set(classification.keys()) == field_names
    assert field_names == set(classification.keys())

    expected_answer_names = {
        "retrieval",
        "embedder",
        "embed_model",
        "vector_store",
        "rerank",
        "query_transform",
        "retrieval_budget_tokens",
        "context_budget_tokens",
        "max_retries",
        "retrieval_pool",
        "generation_prompt",
        "max_input_chars",
        "pre_hooks",
        "post_hooks",
        "llm_provider",
        "offline_mode",
        "openai_model",
    }
    answer_set = {
        name
        for name, entry in classification.items()
        if isinstance(entry, tuple) and entry[0] == "answer_affecting"
    }
    assert answer_set == expected_answer_names

    for name, entry in classification.items():
        assert isinstance(entry, tuple) and len(entry) == 2, name
        category, reason = entry
        assert category in {"answer_affecting", "not_answer_affecting"}, name
        assert isinstance(reason, str) and reason.strip(), name

    secret_fields = {
        "anthropic_api_key",
        "openai_api_key",
        "anthropic_secret_id",
        "openai_secret_id",
        "credential_source",
        "aws_region",
        "openai_region",
    }
    for name in secret_fields:
        assert classification[name][0] == "not_answer_affecting", name

    names_fn = getattr(fingerprint, "answer_affecting_field_names", None)
    assert callable(names_fn)
    assert set(names_fn()) == expected_answer_names

    settings_fn = getattr(fingerprint, "answer_affecting_settings", None)
    assert callable(settings_fn)
    s = Settings(
        _env_file=None,
        anthropic_api_key="canary-anthropic-key-xyz",
        openai_api_key="canary-openai-key-xyz",
        anthropic_secret_id="canary-secret-id-1",
        openai_secret_id="canary-secret-id-2",
        aws_region="region-canary-1",
        openai_region="region-canary-2",
    )
    values = settings_fn(s)
    assert set(values.keys()) == expected_answer_names - {"openai_model"}
    assert set(settings_fn(s, provider="openai").keys()) == expected_answer_names
    assert set(names_fn("anthropic")) == expected_answer_names - {"openai_model"}
    assert set(names_fn("openai")) == expected_answer_names
    blob = json.dumps(values)
    for canary in (
        "canary-anthropic-key-xyz",
        "canary-openai-key-xyz",
        "canary-secret-id-1",
        "canary-secret-id-2",
        "region-canary-1",
        "region-canary-2",
    ):
        assert canary not in blob

    validate = getattr(fingerprint, "validate_settings_classification", None)
    assert callable(validate)
    validate(list(Settings.model_fields), classification)
    with pytest.raises(ValueError):
        validate(
            list(Settings.model_fields) + ["synthetic_unclassified_setting"],
            classification,
        )
    with pytest.raises(ValueError):
        validate(list(Settings.model_fields)[:-1], classification)

    augmented_fields = {
        **Settings.model_fields,
        "injected_future_field": Settings.model_fields["retrieval"],
    }
    monkeypatch.setattr(Settings, "model_fields", augmented_fields)
    assert "injected_future_field" in Settings.model_fields
    with pytest.raises(ValueError):
        validate(list(Settings.model_fields), classification)


def test_secret_and_region_canaries_absent_from_metadata_and_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    canaries = {
        "OPENAI_API_KEY": "CANARY_OPENAI_KEY_7f6e5d4c",
        "ANTHROPIC_API_KEY": "CANARY_ANTH_KEY_1a2b3c4d",
        "ANTHROPIC_SECRET_ID": "CANARY_SECRET_ID_ANTH_9z8y",
        "OPENAI_SECRET_ID": "CANARY_SECRET_ID_OPEN_6x5w",
        "AWS_REGION": "https://user:CANARY_REGION_PASS_4v3t@example.invalid",
        "OPENAI_REGION": "CANARY_OPENAI_REGION_2r1q",
    }
    for key, value in canaries.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    settings = Settings()
    registry = create_registry(settings)
    md = run_metadata(settings, registry)

    preimage_fn = getattr(fingerprint, "behavior_preimage", None)
    assert callable(preimage_fn)
    preimage = preimage_fn(settings=settings, models=registry.models)

    settings_fn = getattr(fingerprint, "answer_affecting_settings", None)
    assert callable(settings_fn)
    answer_values = settings_fn(settings)

    ledger_path = tmp_path / "ledger.jsonl"
    entry = append_entry(
        _good_metrics(),
        path=ledger_path,
        sha=HEAD_SHORT,
        metadata=md,
    )
    rc, gate_output = _call_gate(
        [entry], ledger_path, fingerprint_ok=False, argv=("--provider", "openai")
    )
    ledger_disk = ledger_path.read_text(encoding="utf-8")

    blobs = {
        "preimage_json": json.dumps(preimage, default=str),
        "answer_settings_json": json.dumps(answer_values),
        "metadata_json": json.dumps(md),
        "entry_json": json.dumps(entry),
        "ledger_disk": ledger_disk,
        "gate_output": gate_output,
    }
    for blob_name, text in blobs.items():
        for canary_value in canaries.values():
            assert canary_value not in text, f"{blob_name} leaked a non-answer value"
        assert "CANARY_REGION_PASS_4v3t" not in text
    assert "aws_region" not in answer_values and "openai_region" not in answer_values
    assert "anthropic_api_key" not in answer_values and "openai_api_key" not in answer_values
    assert rc == 0, gate_output


def test_end_to_end_settings_and_fingerprint_freshness_without_mocks(tmp_path: Path) -> None:
    md_hybrid = _metadata_under_env({"RETRIEVAL": "hybrid"})
    md_vector = _metadata_under_env({"RETRIEVAL": "vector"})
    ledger_path = tmp_path / "e2e-history.jsonl"

    with pytest.MonkeyPatch.context() as mp:
        _clean_env_in_context(mp, {"RETRIEVAL": "vector"})
        rc_fresh, out_fresh = _call_gate([_entry(md_vector)], ledger_path, fingerprint_ok=False)
        assert rc_fresh == 0, out_fresh
        assert "behavior fingerprint matches current checkout" in out_fresh

        rc_changed, out_changed = _call_gate([_entry(md_hybrid)], ledger_path, fingerprint_ok=False)
    assert rc_changed == 1
    assert "retrieval" in out_changed


def test_invalid_openai_model_override_fails_gate_cleanly(
    tmp_path: Path,
) -> None:
    md = _metadata_under_env({})
    ledger_path = tmp_path / "invalid-model-history.jsonl"
    with pytest.MonkeyPatch.context() as mp:
        _clean_env_in_context(mp, {"OPENAI_MODEL": "not-a-supported-openai-model"})
        mp.setenv("BALLAST_EVAL_GATE_PROVIDER", "openai")
        rc, out = _call_gate([_entry(md)], ledger_path, argv=("--provider", "openai"))
    assert rc == 1
    assert "Traceback" not in out and "eval gate PASSED" not in out


# ---------------------------------------------------------------------------
# LF normalization in all hash places
# ---------------------------------------------------------------------------


def _write_lf_variants(base_dir: Path, relative_files: dict[str, str]) -> tuple[Path, Path, Path]:
    dirs = []
    for name, sep in (("lf", "\n"), ("crlf", "\r\n"), ("cr", "\r")):
        root = base_dir / name / "corpus"
        root.mkdir(parents=True)
        for rel, text in relative_files.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.replace("\n", sep).encode("utf-8"))
        dirs.append(root)
    return dirs[0], dirs[1], dirs[2]


def test_corpus_lf_crlf_cr_hashes_and_loader_chunks_match(tmp_path: Path) -> None:
    doc = (
        "---\n"
        "source: example\n"
        "url: https://example.invalid/a\n"
        "published: 2026-01-01\n"
        "title: Sample\n"
        "---\n"
        "# Sample heading\n\n"
        "Diversification spreads risk across assets.\n"
    )
    plain = "plain text note line one\nline two with more text\n"
    nested = "# Nested\n\nNested document body text.\n"
    d_lf, d_crlf, d_cr = _write_lf_variants(
        tmp_path,
        {"a.md": doc, "b.txt": plain, "sub/c.md": nested},
    )

    fp_lf = behavior_fingerprint(corpus_dir=d_lf)
    fp_crlf = behavior_fingerprint(corpus_dir=d_crlf)
    fp_cr = behavior_fingerprint(corpus_dir=d_cr)
    assert fp_lf == fp_crlf
    assert fp_lf == fp_cr

    cd_lf = fingerprint.corpus_only_digest(d_lf)
    assert cd_lf == fingerprint.corpus_only_digest(d_crlf)
    assert cd_lf == fingerprint.corpus_only_digest(d_cr)

    chunks_lf = [c.text for c in chunk_corpus(d_lf)]
    assert chunks_lf == [c.text for c in chunk_corpus(d_crlf)]
    assert chunks_lf == [c.text for c in chunk_corpus(d_cr)]


def test_policy_lf_crlf_cr_policy_sha_match(tmp_path: Path) -> None:
    bundled = fingerprint.REPO_ROOT / "src" / "ballast" / "gateway" / "policy.yaml"
    lf_bytes = bundled.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    p_lf = tmp_path / "policy_lf.yaml"
    p_crlf = tmp_path / "policy_crlf.yaml"
    p_cr = tmp_path / "policy_cr.yaml"
    p_lf.write_bytes(lf_bytes)
    p_crlf.write_bytes(lf_bytes.replace(b"\n", b"\r\n"))
    p_cr.write_bytes(lf_bytes.replace(b"\n", b"\r"))

    fp_lf = behavior_fingerprint(policy_path=p_lf)
    fp_crlf = behavior_fingerprint(policy_path=p_crlf)
    fp_cr = behavior_fingerprint(policy_path=p_cr)
    assert fp_lf == fp_crlf
    assert fp_lf == fp_cr

    expected_sha = hashlib.sha256(lf_bytes).hexdigest()
    md_lf = run_metadata(
        Settings(_env_file=None, embedder="hashing"), ModelRegistry(), policy_path=p_lf
    )
    md_crlf = run_metadata(
        Settings(_env_file=None, embedder="hashing"), ModelRegistry(), policy_path=p_crlf
    )
    assert md_lf["policy_sha256"] == expected_sha
    assert md_crlf["policy_sha256"] == expected_sha


def test_source_repo_text_line_endings_fingerprint_match(tmp_path: Path) -> None:
    files = {
        "src/ballast/core/config.py": "VALUE = 1\nOTHER = 'abc'\n",
        "src/ballast/rag/prompts.py": "PROMPT = 'answer from sources'\n",
        "src/ballast/gateway/policy.yaml": "rules: []\n",
        "thresholds.yaml": "hallucination_rate_max: 0.05\n",
        "eval/golden.jsonl": '{"id": "q1"}\n',
        "corpus/a.md": "# A\n\nbody text\n",
    }
    root_lf = tmp_path / "lf-root"
    root_crlf = tmp_path / "crlf-root"
    for base, sep in ((root_lf, "\n"), (root_crlf, "\r\n")):
        for rel, text in files.items():
            target = base / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.replace("\n", sep).encode("utf-8"))

    fp_lf = behavior_fingerprint(root=root_lf)
    fp_crlf = behavior_fingerprint(root=root_crlf)
    assert fp_lf == fp_crlf
    assert fingerprint.corpus_only_digest(root_lf / "corpus") == fingerprint.corpus_only_digest(
        root_crlf / "corpus"
    )


# ---------------------------------------------------------------------------
# Start/end fingerprints and results written before calibration
# ---------------------------------------------------------------------------


def _setup_run_cli_harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mutate_corpus: bool,
    fail_calibration: bool = False,
) -> tuple[Path, Path, Path]:
    docs = tmp_path / "corpus-docs"
    docs.mkdir(parents=True, exist_ok=True)
    doc_file = docs / "a.md"
    doc_file.write_bytes(b"# Alpha\n\nold answer body\n")

    ledger_file = tmp_path / f"history-{int(mutate_corpus)}-{int(fail_calibration)}.jsonl"
    results_dir = tmp_path / f"results-{int(mutate_corpus)}-{int(fail_calibration)}"

    run_s = Settings(
        _env_file=None,
        llm_provider="anthropic",
        embedder="hashing",
        vector_store="memory",
        eval_cache=False,
        pre_hooks=[],
        post_hooks=[],
    )
    monkeypatch.setattr(run_cli, "Settings", lambda: run_s)
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(docs))
    monkeypatch.delenv("BALLAST_EVAL_STRICT_FRONTMATTER", raising=False)
    monkeypatch.delenv("BALLAST_EVAL_POLICY_PATH", raising=False)
    monkeypatch.setattr(run_cli, "create_client", lambda s: object())
    monkeypatch.setattr(runner, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(run_cli, "save_trace", lambda trace: None)
    monkeypatch.setattr(run_cli, "git_sha", lambda: "abc1234")
    monkeypatch.setattr(run_cli, "case_log_path", lambda sha: tmp_path / "cases.jsonl")
    monkeypatch.setattr(
        run_cli,
        "append_entry",
        lambda metrics, **kw: ledger.append_entry(metrics, path=ledger_file, **kw),
    )
    monkeypatch.setattr(
        run_cli,
        "load_golden",
        lambda: [
            GoldenRecord(
                id="q1",
                question="What is alpha?",
                category="answerable",
                expected="alpha",
            )
        ],
    )
    monkeypatch.setattr(calibration, "load_labels", lambda: [])

    def fake_agreement(labels: Any, judge: Any) -> float:
        if fail_calibration:
            raise LLMError("calibration service unavailable")
        return 1.0

    monkeypatch.setattr(calibration, "agreement", fake_agreement)

    def fake_run_evaluation(records: Any, *, store: Any, **kwargs: Any) -> EvalResult:
        if mutate_corpus:
            doc_file.write_bytes(b"# Alpha\n\nbrand new answer written during evaluation\n")
        return EvalResult(
            n=len(records),
            metrics=_good_metrics(),
            intervals={},
            per_category={},
            cases=[],
        )

    monkeypatch.setattr(run_cli, "run_evaluation", fake_run_evaluation)
    monkeypatch.setattr("sys.argv", ["run_cli"])
    return docs, ledger_file, results_dir


def test_corpus_edit_during_run_keeps_results_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    docs, ledger_file, results_dir = _setup_run_cli_harness(
        tmp_path / "mutated", monkeypatch, mutate_corpus=True
    )
    before_fp = behavior_fingerprint(corpus_dir=docs)
    with pytest.raises(SystemExit) as stop:
        run_cli.main()
    out = capsys.readouterr().out
    assert stop.value.code == 1

    after_fp = behavior_fingerprint(corpus_dir=docs)
    assert after_fp != before_fp, "corpus edit during run did not reach disk"
    assert ledger.read_history(ledger_file) == []
    assert len(ledger.read_history(ledger_file)) == 0
    saved = sorted(results_dir.glob("*.json"))
    assert len(saved) == 1
    payload = json.loads(saved[0].read_text(encoding="utf-8"))
    assert isinstance(payload["metrics"], dict) and "cases" in payload
    assert payload["metrics"] == _good_metrics()
    lowered = out.lower()
    assert "fingerprint" in lowered and "ledger" in out and "NOT written" in out

    # Unchanged control run appends exactly one ledger row with the matching fingerprint.
    docs_c, ledger_c, results_c = _setup_run_cli_harness(
        tmp_path / "unchanged", monkeypatch, mutate_corpus=False
    )
    run_cli.main()
    capsys.readouterr()
    rows_c = ledger.read_history(ledger_c)
    assert len(rows_c) == 1
    assert len(str(rows_c[0]["behavior_fingerprint"])) == 64
    expected_md = run_metadata(
        Settings(
            _env_file=None,
            llm_provider="anthropic",
            embedder="hashing",
            vector_store="memory",
            eval_cache=False,
            pre_hooks=[],
            post_hooks=[],
        ),
        ModelRegistry(),
        corpus_dir=docs_c,
    )
    assert rows_c[0]["behavior_fingerprint"] == expected_md["behavior_fingerprint"]
    assert len(list(results_c.glob("*.json"))) == 1


def test_calibration_failure_saves_results_file_and_never_appends_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _docs, ledger_file, results_dir = _setup_run_cli_harness(
        tmp_path / "cal-fail", monkeypatch, mutate_corpus=False, fail_calibration=True
    )
    with pytest.raises(SystemExit) as stop:
        run_cli.main()
    assert stop.value.code == 1

    assert ledger.read_history(ledger_file) == []
    assert not ledger_file.exists()
    saved = sorted(results_dir.glob("*.json"))
    assert len(saved) == 1
    payload = json.loads(saved[0].read_text(encoding="utf-8"))
    assert isinstance(payload["metrics"], dict) and "cases" in payload
    out = capsys.readouterr().out
    assert "judge calibration failed" in out
    assert "ledger NOT updated" in out
    assert "results" in out


# ---------------------------------------------------------------------------
# All v2 metrics required and finite; all-refused runs fail clearly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("metric", "mode"),
    _MISSING_METRIC_DAMAGE_CASES,
    ids=[f"{m}-{mode}" for m, mode in _MISSING_METRIC_DAMAGE_CASES],
)
def test_required_v2_metrics_missing_or_bad_type_fail(
    metric: str, mode: str, tmp_path: Path
) -> None:
    md = _metadata_under_env({})
    ledger_path = tmp_path / "metrics-history.jsonl"

    rc_control, out_control = _call_gate([_entry(md)], ledger_path)
    assert rc_control == 0, out_control

    damaged = _good_metrics()
    if mode == "missing":
        damaged.pop(metric)
    elif mode == "str":
        damaged[metric] = "not-a-number"
    else:
        raise AssertionError(f"unexpected mode {mode}")

    rc, out = _call_gate([_entry(md, metrics=damaged)], ledger_path)
    assert rc == 1
    assert metric in out
    assert "Traceback" not in out and "eval gate PASSED" not in out


@pytest.mark.parametrize("metric", _ALL_17_METRIC_NAMES)
@pytest.mark.parametrize("mode", ["missing", "none", "nan", "pos_inf", "neg_inf", "str", "bool"])
def test_all_seventeen_metrics_damage_matrix_fails_closed(
    metric: str, mode: str, tmp_path: Path
) -> None:
    md = _metadata_under_env({})
    ledger_path = tmp_path / "metrics-matrix-history.jsonl"
    damaged: dict[str, Any] = _good_metrics()
    if mode == "missing":
        damaged.pop(metric)
    elif mode == "none":
        damaged[metric] = None
    elif mode == "nan":
        damaged[metric] = float("nan")
    elif mode == "pos_inf":
        damaged[metric] = float("inf")
    elif mode == "neg_inf":
        damaged[metric] = float("-inf")
    elif mode == "str":
        damaged[metric] = "bad"
    elif mode == "bool":
        damaged[metric] = True

    # NaN serializes via json.dumps default allow_nan; gate must handle non-finite floats too.
    rc, out = _call_gate([_entry(md, metrics=damaged)], ledger_path)
    assert rc == 1
    assert metric in out
    assert "Traceback" not in out and "KeyError" not in out


def test_required_metrics_constant_matches_runner_and_cli_keys() -> None:
    required = getattr(gate, "V2_REQUIRED_METRICS", None)
    assert isinstance(required, tuple)
    assert len(required) == 17 and len(set(required)) == 17
    assert set(required) == set(_ALL_17_METRIC_NAMES)

    cases = [
        CaseResult(
            id="q1",
            category="answerable",
            should_decline=False,
            refused=False,
            faithfulness=0.95,
            latency_s=1.0,
            cost_usd=0.004,
            relevancy=0.95,
            context_precision=0.85,
            context_recall=0.9,
            citation_support_precision=0.9,
            citation_support_recall=0.88,
        )
    ]
    summary = summarize(cases)
    assert set(summary.metrics) == set(required) - {"judge_agreement"}
    with_judge = {**summary.metrics, "judge_agreement": 0.9}
    assert set(with_judge) == set(required)
    assert set(_good_metrics()) == set(required)


def test_all_refused_run_fails_with_citation_unmeasured_message(tmp_path: Path) -> None:
    refused_cases = [
        CaseResult(
            id="q1",
            category="adversarial",
            should_decline=True,
            refused=True,
            faithfulness=None,
            latency_s=0.5,
            cost_usd=0.001,
        ),
        CaseResult(
            id="q2",
            category="adversarial",
            should_decline=True,
            refused=True,
            faithfulness=None,
            latency_s=0.5,
            cost_usd=0.001,
        ),
    ]
    summary = summarize(refused_cases)
    assert "citation_support_precision_mean" not in summary.metrics
    assert "citation_support_recall_mean" not in summary.metrics

    metrics = _good_metrics()
    metrics.pop("citation_support_precision_mean")
    metrics.pop("citation_support_recall_mean")
    md = _metadata_under_env({})
    ledger_path = tmp_path / "all-refused-history.jsonl"

    rc, out = _call_gate([_entry(md, metrics=metrics)], ledger_path)
    assert rc == 1
    assert "citation metrics unmeasured" in out
    assert "all questions refused" in out
    assert "citation_support_precision_mean" in out
    assert "citation_support_recall_mean" in out
    assert "Traceback" not in out and "KeyError" not in out


def test_partial_refusal_with_citation_scores_evaluates_normally(tmp_path: Path) -> None:
    cases = [
        CaseResult(
            id="q1",
            category="answerable",
            should_decline=False,
            refused=False,
            faithfulness=0.95,
            latency_s=1.0,
            cost_usd=0.003,
            relevancy=0.95,
            context_precision=0.9,
            context_recall=0.9,
            citation_support_precision=0.9,
            citation_support_recall=0.9,
        ),
        CaseResult(
            id="q2",
            category="adversarial",
            should_decline=True,
            refused=True,
            faithfulness=None,
            latency_s=0.5,
            cost_usd=0.001,
        ),
    ]
    summary = summarize(cases)
    assert "citation_support_precision_mean" in summary.metrics
    metrics = _good_metrics()
    metrics["citation_support_precision_mean"] = summary.metrics["citation_support_precision_mean"]
    metrics["citation_support_recall_mean"] = summary.metrics["citation_support_recall_mean"]
    md = _metadata_under_env({})
    ledger_path = tmp_path / "partial-refused-history.jsonl"
    rc, out = _call_gate([_entry(md, metrics=metrics)], ledger_path)
    assert rc == 0, out


# ---------------------------------------------------------------------------
# Later rows with unreadable provider attribution fail the gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_provider", _BAD_PROVIDER_VALUES)
def test_later_row_with_malformed_provider_fails_instead_of_skipping(
    bad_provider: Any, tmp_path: Path
) -> None:
    md_good = _metadata_under_env({})
    good_row = _entry(md_good)
    bad_metrics = {**_good_metrics(), "hallucination_rate": 0.5}
    later_bad = _entry(
        {**md_good, "provider": bad_provider},
        metrics=bad_metrics,
        sha="bad0001",
    )
    ledger_path = tmp_path / "provider-history.jsonl"
    rc, out = _call_gate([good_row, later_bad], ledger_path)
    assert rc == 1
    assert "provider" in out
    assert "later" in out
    assert "ledger index 1" in out
    assert "malformed provider metadata" in out
    assert "eval gate PASSED" not in out


def test_nonhistorical_missing_provider_after_good_row_fails(tmp_path: Path) -> None:
    md_good = _metadata_under_env({})
    good_row = _entry(md_good)
    missing_provider_md = dict(md_good)
    missing_provider_md.pop("provider", None)
    later_row = _entry(missing_provider_md, sha="deadbee")

    ledger_path = tmp_path / "missing-provider-history.jsonl"
    rc, out = _call_gate([good_row, later_row], ledger_path)
    assert rc == 1
    assert "missing provider metadata" in out
    assert "later" in out or "after" in out
    assert "eval gate PASSED" not in out


# ---------------------------------------------------------------------------
# Only the four known historical rows get legacy handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("schema_version", _BAD_SCHEMA_VERSIONS)
def test_nonhistorical_wrong_schema_version_fails(schema_version: int, tmp_path: Path) -> None:
    md = _metadata_under_env({})
    ledger_path = tmp_path / "schema-history.jsonl"

    control = _entry(md)
    control["schema_version"] = 2
    rc_ok, out_ok = _call_gate([control], ledger_path)
    assert rc_ok == 0, out_ok

    row = _entry(md)
    row["schema_version"] = schema_version
    rc, out = _call_gate([row], ledger_path)
    assert rc == 1
    assert "schema_version" in out
    assert "eval gate PASSED" not in out


def test_nonhistorical_legacy_shape_at_head_does_not_use_legacy_staleness(
    tmp_path: Path,
) -> None:
    row = {
        "sha": HEAD_SHORT,
        "timestamp": "2027-01-01T00:00:00+00:00",
        "metrics": _good_metrics(),
        "intervals": {},
        "n": 89,
        "provider": "anthropic",
    }
    ledger_path = tmp_path / "legacy-shape-history.jsonl"
    rc, out = _call_gate([row], ledger_path)
    assert rc == 1
    assert "schema_version" in out and "behavior_fingerprint" in out
    assert "eval gate PASSED" not in out


@pytest.mark.parametrize("bad_version", [True, "2", 2.0, None, 1, 3, 0])
def test_all_non_exact_int_two_versions_and_missing_fields_fail_closed(
    bad_version: Any, tmp_path: Path
) -> None:
    provenance = gate.KNOWN_LEGACY_ROW_SHA256
    assert len(provenance) == 4
    assert all(isinstance(key, str) and len(key) == 64 for key in provenance)

    md = _metadata_under_env({})
    ledger_path = tmp_path / "schema-matrix-history.jsonl"
    row = _entry(md)
    row["schema_version"] = bad_version
    rc, out = _call_gate([row], ledger_path)
    assert rc == 1 and "schema_version" in out

    missing_sv = dict(row)
    missing_sv.pop("schema_version", None)
    rc_m, _ = _call_gate([missing_sv], ledger_path)
    assert rc_m == 1

    for bad_fp in ("short", "A" * 64, "g" * 64, 123, None):
        bad_fp_row = _entry({**md, "behavior_fingerprint": bad_fp})
        rc_fp, _ = _call_gate([bad_fp_row], ledger_path)
        assert rc_fp == 1


# ---------------------------------------------------------------------------
# Labels, symlink aliases, and provenance supplementary regression tests
# ---------------------------------------------------------------------------


def _mini_repo(root: Path, *, include_labels: bool = True) -> Path:
    files = {
        "src/ballast/rag/sample_prompt.py": "PROMPT = 'grounded answer'\n",
        "src/ballast/gateway/policy.yaml": "rules: []\n",
        "eval/golden.jsonl": '{"id": "q1"}\n',
        "thresholds.yaml": "hallucination_rate_max: 0.05\n",
        "corpus/a.md": "# A\n\nbody text\n",
    }
    if include_labels:
        files["eval/labels.jsonl"] = '{"id": "q1", "supported": true}\n'
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))
    return root


def test_labels_jsonl_edit_and_line_endings_in_fingerprint(tmp_path: Path) -> None:
    root = _mini_repo(tmp_path / "mini-labels")
    labels_path = root / "eval" / "labels.jsonl"
    original_lf = labels_path.read_bytes().replace(b"\r\n", b"\n")

    fp0 = behavior_fingerprint(root=root)
    labels_path.write_bytes(original_lf.replace(b"true", b"false"))
    fp_edited = behavior_fingerprint(root=root)
    assert fp_edited != fp0

    labels_path.write_bytes(original_lf.replace(b"\n", b"\r\n"))
    assert behavior_fingerprint(root=root) == fp0
    labels_path.write_bytes(original_lf.replace(b"\n", b"\r"))
    assert behavior_fingerprint(root=root) == fp0

    labels_path.unlink()
    fp_missing = behavior_fingerprint(root=root)
    assert isinstance(fp_missing, str) and len(fp_missing) == 64
    assert fp_missing != fp0

    bare_root = _mini_repo(tmp_path / "mini-no-labels", include_labels=False)
    assert len(behavior_fingerprint(root=bare_root)) == 64


def test_symlink_alias_logical_paths_both_hashed_without_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = (tmp_path / "docs").resolve()
    d.mkdir()
    (d / "c.txt").write_bytes(b"plain c\n")
    f0 = behavior_fingerprint(corpus_dir=d)
    d0 = fingerprint.corpus_only_digest(d)

    # Real second file stands in for an on-disk file symlink z.md -> c.txt on platforms where
    # symlink creation needs privileges; Path.resolve is simulated below exactly like a symlink.
    (d / "z.md").write_bytes(b"plain c\n")
    real_resolve = Path.resolve

    def fake_resolve(self: Path, *args: Any, **kwargs: Any) -> Path:
        if self.name == "z.md":
            return real_resolve(d / "c.txt", *args, **kwargs)
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    assert len(iter_corpus_paths(d)) == 2

    f1 = behavior_fingerprint(corpus_dir=d)
    assert f0 != f1

    preimage_fn = getattr(fingerprint, "behavior_preimage", None)
    assert callable(preimage_fn)
    preimage = preimage_fn(corpus_dir=d)
    identity = preimage["corpus_root_identity"]
    file_keys = [row[0] for row in preimage["files"]]
    assert f"{identity}/c.txt" in file_keys
    assert f"{identity}/z.md" in file_keys
    assert fingerprint.corpus_only_digest(d) != d0


def test_provenance_and_lockfile_limits_documented_behavior_unchanged(
    tmp_path: Path,
) -> None:
    # Lockfile is not a preimage input.
    mroot = _mini_repo(tmp_path / "mini-lock")
    lock_path = mroot / "requirements.lock"
    lock_path.write_bytes(b"alpha==1.0\nbeta==2.0\n")
    fp_lock_a = behavior_fingerprint(root=mroot)
    lock_path.write_bytes(b"alpha==1.0\nbeta==99.0\n")
    fp_lock_b = behavior_fingerprint(root=mroot)
    assert fp_lock_a == fp_lock_b
    entries_keys = [
        key for key, _ in fingerprint._behavior_entries(mroot, mroot / "corpus", "corpus")
    ]
    assert all("requirements.lock" not in key for key in entries_keys)

    # External folder base-name identity vs same base name under another parent.
    docs_a = tmp_path / "loc-a" / "shared-docs"
    docs_a.mkdir(parents=True)
    (docs_a / "a.md").write_bytes(b"# A\n\nbody alpha\n")
    fp_docs_a = behavior_fingerprint(corpus_dir=docs_a)
    docs_renamed = tmp_path / "loc-a" / "renamed-docs"
    docs_a.rename(docs_renamed)
    assert behavior_fingerprint(corpus_dir=docs_renamed) != fp_docs_a

    same_b = tmp_path / "loc-b" / "shared-docs"
    same_b.mkdir(parents=True)
    (same_b / "a.md").write_bytes(b"# A\n\nbody alpha\n")
    assert behavior_fingerprint(corpus_dir=same_b) == fp_docs_a

    # Custom policy label for byte-identical bundled policy copy.
    bundled = fingerprint.REPO_ROOT / "src" / "ballast" / "gateway" / "policy.yaml"
    copy_policy = tmp_path / "policy-copy.yaml"
    copy_policy.write_bytes(bundled.read_bytes())
    md_default = run_metadata(Settings(_env_file=None, embedder="hashing"), ModelRegistry())
    md_copy = run_metadata(
        Settings(_env_file=None, embedder="hashing"),
        ModelRegistry(),
        policy_path=copy_policy,
    )
    assert md_default["policy_sha256"] == md_copy["policy_sha256"]
    assert md_default["behavior_fingerprint"] != md_copy["behavior_fingerprint"]
