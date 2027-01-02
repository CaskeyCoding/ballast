"""Whole-row historical identity, model input hygiene, index isolation, and gate guards."""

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
from ballast.core.config import DEFAULT_MODELS, ModelRegistry, Settings
from ballast.core.embed import HashingEmbedder
from ballast.core.providers import create_registry
from ballast.core.store import get_store as core_get_store
from ballast.eval import fingerprint, gate, ledger, run_cli, runner
from ballast.eval.runner import EvalResult
from ballast.eval.schema import GoldenRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
HISTORY_PATH = REPO_ROOT / "eval" / "history.jsonl"

_CLEAR_ENV_NAMES = (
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
    "CREDENTIAL_SOURCE",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_SECRET_ID",
    "OPENAI_SECRET_ID",
    "ANTHROPIC_BASE_URL",
    "OPENAI_BASE_URL",
    "AWS_REGION",
    "OPENAI_REGION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "EVAL_CACHE",
    "CACHE_ENABLED",
    "RUN_BUDGET_USD",
    "BALLAST_EVAL_GATE_ALLOW_STALE",
    "BALLAST_EVAL_GATE_MAX_BEHIND",
    "BALLAST_EVAL_GATE_PROVIDER",
    "BALLAST_EVAL_CORPUS_DIR",
    "BALLAST_EVAL_STRICT_FRONTMATTER",
    "BALLAST_EVAL_POLICY_PATH",
)


@pytest.fixture(autouse=True)
def _clean_run_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in _CLEAR_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EMBEDDER", "hashing")


def _passing_metrics() -> dict[str, float]:
    metrics: dict[str, float] = {name: 0.9 for name in gate.V2_REQUIRED_METRICS}
    metrics.update(
        {
            "faithfulness_mean": 0.98,
            "answer_relevancy_mean": 0.98,
            "context_precision_mean": 0.85,
            "context_recall_mean": 0.96,
            "hallucination_rate": 0.0,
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
    )
    return metrics


def _real_rows() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _real_row(short_sha: str) -> dict[str, Any]:
    for row in _real_rows():
        if row.get("sha") == short_sha:
            return dict(row)
    raise AssertionError(f"real historical row missing: {short_sha}")


def _full_a14a51c_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "a14a51c"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "a14a51c8a81e9054178b82c93e09746303292b4e"


def _bs() -> str:
    return chr(92)


def _win_model_path() -> str:
    bs = _bs()
    return "C:" + bs + "Users" + bs + "someone" + bs + "models" + bs + "m"


def _hostile_embed_value(kind: str) -> str:
    bs = _bs()
    if kind == "win-backslash":
        return _win_model_path()
    if kind == "win-forward":
        return "C:" + "/Users/someone/models/m"
    if kind == "posix-home":
        return "/home/someone/models/m"
    if kind == "unc-share":
        return bs + bs + "server" + bs + "share"
    if kind == "parent-dir":
        return "../models/m"
    if kind == "home-tilde":
        return "~/models/m"
    if kind == "sk-canary":
        return "sk-" + "canary"
    if kind == "sk-long-token":
        return "sk-" + "a" * 48
    raise AssertionError(f"unknown hostile kind {kind}")


def _hostile_fragment(kind: str, value: str) -> str:
    if kind in {"sk-canary", "sk-long-token"}:
        return value
    if kind == "unc-share":
        return "server"
    return "someone" if "someone" in value else value


def _spoof_row_for_variant(variant: str) -> dict[str, Any]:
    minimal = {"hallucination_rate": 0.01, "refusal_accuracy": 1.0}
    if variant == "minimal-short-sha":
        return {"sha": "a14a51c", "metrics": dict(minimal), "n": 89}
    if variant == "minimal-full-sha":
        return {"sha": _full_a14a51c_sha(), "metrics": dict(minimal), "n": 89}
    if variant == "invented-prefix-sha":
        return {"sha": "7059b34" + "0" * 33, "metrics": dict(minimal), "n": 89}
    if variant == "null-schema-version":
        return {"sha": "a14a51c", "schema_version": None, "metrics": dict(minimal), "n": 89}
    if variant == "real-row-timestamp-change":
        row = _real_row("5550495")
        row["timestamp"] = "2026-08-17T00:00:00+00:00"
        return row
    if variant == "real-row-metric-change":
        row = _real_row("5550495")
        metrics = dict(row["metrics"])
        metrics["faithfulness_mean"] = 0.99
        row["metrics"] = metrics
        return row
    if variant == "real-row-added-key":
        row = _real_row("5550495")
        row["extra_note"] = "altered"
        return row
    if variant == "explicit-openai-provider-spoof":
        return {
            "sha": "a14a51c",
            "provider": "openai",
            "metrics": dict(minimal),
            "n": 89,
        }
    raise AssertionError(f"unknown variant {variant}")


def _run_gate(
    entries: list[dict[str, Any]],
    *,
    argv: tuple[str, ...] = (),
    overrides: dict[str, str] | None = None,
    patch_behind: int | None = 0,
    patch_fp_match: bool = True,
) -> tuple[int, str]:
    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        for name in (
            gate.STALE_OVERRIDE_ENV,
            gate.MAX_BEHIND_ENV,
            gate.PROVIDER_ENV,
        ):
            mp.delenv(name, raising=False)
        for key, value in (overrides or {}).items():
            mp.setenv(key, value)
        mp.setattr(gate, "read_history", lambda: [dict(e) for e in entries])
        if patch_behind is not None:
            mp.setattr(gate, "commits_behind", lambda sha: patch_behind)
        if patch_fp_match:
            mp.setattr(gate, "_fingerprint_matches", lambda recorded: True)
        rc = -1
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                rc = gate.main(list(argv))
            except Exception as exc:
                rc = -999
                print(f"unexpected gate exception: {type(exc).__name__}: {exc}")
    return rc, buf.getvalue()


# ---------------------------------------------------------------------------
# Historical whole-row hash guard tests (mapped RED cases all return base exit 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant",
    [
        "minimal-short-sha",
        "minimal-full-sha",
        "invented-prefix-sha",
        "null-schema-version",
        "real-row-timestamp-change",
        "real-row-metric-change",
        "real-row-added-key",
        "explicit-openai-provider-spoof",
    ],
)
def test_spoof_historical_rows_refused_with_stale_override(variant: str) -> None:
    row = _spoof_row_for_variant(variant)
    argv = ("--provider", "openai") if variant == "explicit-openai-provider-spoof" else ()
    override_sets = (
        {"BALLAST_EVAL_GATE_ALLOW_STALE": "1"},
        {"BALLAST_EVAL_GATE_ALLOW_STALE": "1", "BALLAST_EVAL_GATE_MAX_BEHIND": "100"},
    )
    results = []
    for overrides in override_sets:
        rc, out = _run_gate([row], argv=argv, overrides=overrides, patch_behind=None)
        results.append((overrides, rc, out))
    rcs = [rc for _ov, rc, _out in results]
    assert rcs == [1, 1], f"spoof {variant} passed gate under override: {results}"


@pytest.mark.parametrize(
    "variant",
    ["minimal-short-sha", "minimal-full-sha", "null-schema-version"],
)
def test_spoof_historical_rows_refused_with_max_behind_override(variant: str) -> None:
    row = _spoof_row_for_variant(variant)
    rc, out = _run_gate(
        [row],
        overrides={"BALLAST_EVAL_GATE_MAX_BEHIND": "100"},
        patch_behind=None,
    )
    assert rc == 1, f"expected exit 1 under max-behind override, got rc={rc} out={out}"


def test_exact_four_real_rows_match_whole_row_hash_recipe() -> None:
    real_rows = _real_rows()[:4]
    assert len(real_rows) == 4
    known = getattr(gate, "KNOWN_LEGACY_ROW_SHA256", None)
    hash_fn = getattr(gate, "historical_row_sha256", None)
    assert isinstance(known, dict) and len(known) == 4
    assert callable(hash_fn)
    recomputed = {hash_fn(row) for row in real_rows}
    assert recomputed == set(known.keys())
    for row in real_rows:
        assert gate._is_known_legacy_entry(row) is True
        canonical = json.dumps(
            dict(row), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        assert hash_fn(row) == hashlib.sha256(canonical).hexdigest()
        provider, reason = gate.attribute_entry_provider(row)
        assert provider == "anthropic"
        assert "documented historical Claude row attribution" in reason


def test_spoof_rows_fail_when_appended_to_real_ledger_under_every_override() -> None:
    real_rows = _real_rows()
    variants = [
        "minimal-short-sha",
        "minimal-full-sha",
        "invented-prefix-sha",
        "null-schema-version",
        "real-row-timestamp-change",
        "real-row-metric-change",
        "real-row-added-key",
        "explicit-openai-provider-spoof",
    ]
    override_sets = [
        {},
        {"BALLAST_EVAL_GATE_ALLOW_STALE": "1"},
        {"BALLAST_EVAL_GATE_MAX_BEHIND": "100"},
        {"BALLAST_EVAL_GATE_ALLOW_STALE": "1", "BALLAST_EVAL_GATE_MAX_BEHIND": "100"},
    ]
    for variant in variants:
        spoof = _spoof_row_for_variant(variant)
        for overrides in override_sets:
            rc_a, out_a = _run_gate(real_rows + [spoof], overrides=overrides, patch_behind=None)
            assert rc_a == 1, f"spoof {variant} accepted for anthropic: {overrides} {out_a}"
            rc_o, out_o = _run_gate(
                real_rows + [spoof],
                argv=("--provider", "openai"),
                overrides=overrides,
                patch_behind=None,
            )
            assert rc_o == 1, f"spoof {variant} accepted for openai: {overrides} {out_o}"


def test_nonhistorical_spoof_fields_never_match_by_schema_or_provider() -> None:
    last_real = _real_row("a14a51c")
    variants = [
        dict(last_real, provider="anthropic"),
        dict(last_real, provider="openai"),
        dict(last_real, schema_version=None),
        dict(last_real, behavior_fingerprint="0" * 64),
        dict(last_real, sha="A14A51C"),
    ]
    for row in variants:
        assert gate._is_known_legacy_entry(row) is False
        assert gate._is_complete_baseline_entry(row) is False


# ---------------------------------------------------------------------------
# Model input validation and ledger string hygiene tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path_kind",
    [
        "win-backslash",
        "win-forward",
        "posix-home",
        "unc-share",
        "parent-dir",
        "home-tilde",
        "sk-canary",
        "sk-long-token",
    ],
)
def test_embed_model_rejected_before_index_or_model_calls(
    path_kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad = _hostile_embed_value(path_kind)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# Alpha\n\nalpha body text\n", encoding="utf-8")

    s_obj = Settings(
        _env_file=None,
        llm_provider="anthropic",
        embedder="hashing",
        embed_model=bad,
        vector_store="memory",
        eval_cache=False,
        pre_hooks=[],
        post_hooks=[],
    )
    monkeypatch.setattr(run_cli, "Settings", lambda: s_obj)
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(docs))
    monkeypatch.delenv("BALLAST_EVAL_STRICT_FRONTMATTER", raising=False)
    monkeypatch.delenv("BALLAST_EVAL_POLICY_PATH", raising=False)

    calls = {"embedder": 0, "store": 0, "index": 0, "client": 0}
    real_embedder = run_cli.get_embedder
    real_store = run_cli.get_store
    real_index = run_cli.build_index

    def spy_embedder(*args: Any, **kwargs: Any) -> Any:
        calls["embedder"] += 1
        return real_embedder(*args, **kwargs)

    def spy_store(name: str, *, chroma_dir: Path) -> Any:
        calls["store"] += 1
        return real_store(name, chroma_dir=chroma_dir)

    def spy_index(*args: Any, **kwargs: Any) -> Any:
        calls["index"] += 1
        return real_index(*args, **kwargs)

    def spy_client(settings: Any) -> Any:
        calls["client"] += 1
        return object()

    monkeypatch.setattr(run_cli, "get_embedder", spy_embedder)
    monkeypatch.setattr(run_cli, "get_store", spy_store)
    monkeypatch.setattr(run_cli, "build_index", spy_index)
    monkeypatch.setattr(run_cli, "create_client", spy_client)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run_cli, "case_log_path", lambda sha: tmp_path / "cases.jsonl")
    monkeypatch.setattr(run_cli, "save_trace", lambda trace: None)
    monkeypatch.setattr(run_cli, "git_sha", lambda: "abc1234")
    monkeypatch.setattr(calibration, "load_labels", lambda: [])
    monkeypatch.setattr(calibration, "agreement", lambda labels, judge: 1.0)
    ledger_file = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(
        run_cli,
        "append_entry",
        lambda metrics, **kw: ledger.append_entry(metrics, path=ledger_file, **kw),
    )
    monkeypatch.setattr("sys.argv", ["run_cli"])

    rc = 0
    try:
        run_cli.main()
    except SystemExit as exc:
        rc = int(exc.code or 0)
    except Exception as exc:
        rc = -1
        print(f"run raised {type(exc).__name__}: {exc}")
    out = capsys.readouterr().out
    ledger_rows = ledger.read_history(ledger_file)

    assert rc == 1, f"expected preflight exit 1, got rc={rc} calls={calls} out={out!r}"
    assert calls == {"embedder": 0, "store": 0, "index": 0, "client": 0}, calls
    assert ledger_rows == [] and not ledger_file.exists()
    assert "eval run rejected before indexing or model calls" in out
    assert bad not in out and _hostile_fragment(path_kind, bad) not in out


@pytest.mark.parametrize(
    ("field", "value_kind"),
    [
        ("embed_model", "win-backslash"),
        ("embed_model", "win-forward"),
        ("embed_model", "sk-canary"),
        ("embed_model", "sk-long-token"),
        ("openai_model", "sk-canary"),
        ("openai_model", "win-backslash"),
        ("generation_prompt", "win-backslash"),
        ("generation_prompt", "sk-canary"),
        ("pre_hooks", "win-backslash"),
        ("post_hooks", "sk-canary"),
        ("corpus_root_identity", "sk-canary"),
    ],
)
def test_run_metadata_never_serializes_hostile_strings(
    field: str, value_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = _hostile_embed_value(value_kind)
    kwargs: dict[str, Any] = {
        "_env_file": None,
        "llm_provider": "anthropic",
        "embedder": "hashing",
    }
    identity_arg: str | None = None
    if field == "corpus_root_identity":
        identity_arg = bad
    elif field in ("pre_hooks", "post_hooks"):
        kwargs[field] = [bad]
    else:
        kwargs[field] = bad
    s = Settings(**kwargs)

    rejected = False
    md: dict[str, Any] | None = None
    err_text = ""
    try:
        if identity_arg is not None:
            md = fingerprint.run_metadata(s, ModelRegistry(), corpus_root_identity=identity_arg)
        else:
            md = fingerprint.run_metadata(s, ModelRegistry())
    except ValueError as exc:
        rejected = True
        err_text = str(exc)
    except Exception as exc:
        err_text = f"{type(exc).__name__}: {exc}"

    serialized = json.dumps(md) if md is not None else ""
    frag = _hostile_fragment(value_kind, bad)
    assert (
        rejected or frag not in serialized
    ), f"hostile value for {field} ({value_kind}) serialized without rejection: {serialized}"
    assert frag not in err_text, f"validator exception echoed hostile fragment: {err_text}"


def test_valid_model_ids_and_labels_pass_validators() -> None:
    model_validator = getattr(fingerprint, "validate_model_identifier_value", None)
    label_validator = getattr(fingerprint, "validate_prompt_label_value", None)
    assert callable(model_validator) and callable(label_validator)
    for good_model in (
        "all-MiniLM-L6-v2",
        "all-MiniLM-L12-v2",
        "hash-v1",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "gpt-6.2-sol",
        "gpt-6-luna",
        "gpt-5.4-mini",
        "gpt-5.4-mini-2026-03-17",
        "gpt-6.1-terra",
        "sentence-transformers/all-MiniLM-L6-v2",
        "intfloat/e5-small",
    ):
        model_validator(good_model, "embed_model")
    for good_label in ("default", "concise", "terse"):
        label_validator(good_label, "generation_prompt")


def test_openai_key_like_model_rejected_at_preflight_for_openai_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    validate_inputs = getattr(run_cli, "validate_run_model_inputs", None)
    assert callable(validate_inputs)
    s = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_model="sk-" + "canary",
        embed_model="all-MiniLM-L6-v2",
    )
    with pytest.raises(ValueError):
        validate_inputs(s)


# ---------------------------------------------------------------------------
# Fresh per-run temporary vector index isolation tests (Chroma backend)
# ---------------------------------------------------------------------------


def _tree_snapshot(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _run_chroma_cli_with_stand_in_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    seed_files: dict[str, str],
    eval_files: dict[str, str],
    query: str,
    raise_in_eval: bool = False,
) -> tuple[Any, list[list[str]], list[Path], dict[str, str], dict[str, str]]:
    user_db = tmp_path / "user-chroma-db"
    emb = HashingEmbedder()

    seed_dir = tmp_path / "seed-docs"
    seed_dir.mkdir()
    for rel, text in seed_files.items():
        target = seed_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    seed_store = core_get_store("chroma", chroma_dir=user_db)
    run_cli.build_index(seed_dir, emb, store=seed_store, strict_frontmatter=False)
    seed_count = seed_store.count()
    assert seed_count > 0

    snap_before = _tree_snapshot(user_db)
    eval_dir = tmp_path / "eval-docs"
    eval_dir.mkdir()
    for rel, text in eval_files.items():
        target = eval_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    run_s = Settings(
        _env_file=None,
        llm_provider="anthropic",
        vector_store="chroma",
        chroma_dir=user_db,
        embedder="hashing",
        embed_model="all-MiniLM-L6-v2",
        eval_cache=False,
        pre_hooks=[],
        post_hooks=[],
    )
    monkeypatch.setattr(run_cli, "Settings", lambda: run_s)
    monkeypatch.setattr(run_cli, "get_embedder", lambda *a, **k: emb)
    monkeypatch.setattr(run_cli, "create_client", lambda s: object())

    store_dirs: list[Path] = []
    real_get_store = run_cli.get_store

    def spy_get_store(name: str, *, chroma_dir: Path) -> Any:
        store_dirs.append(Path(chroma_dir))
        return real_get_store(name, chroma_dir=chroma_dir)

    monkeypatch.setattr(run_cli, "get_store", spy_get_store)
    observed: list[list[str]] = []

    def fake_eval(records: Any, *, store: Any, **kwargs: Any) -> EvalResult:
        k = min(5, max(1, store.count()))
        hits = store.search(emb.embed(query), k=k)
        ids = [h.chunk.chunk_id if hasattr(h, "chunk") else h[0].chunk_id for h in hits]
        observed.append(ids)
        if raise_in_eval:
            raise RuntimeError("simulated mid-run evaluation failure")
        return EvalResult(
            n=len(records),
            metrics=_passing_metrics(),
            intervals={},
            per_category={},
            cases=[],
        )

    monkeypatch.setattr(run_cli, "run_evaluation", fake_eval)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run_cli, "case_log_path", lambda sha: tmp_path / "cases.jsonl")
    monkeypatch.setattr(run_cli, "save_trace", lambda trace: None)
    monkeypatch.setattr(run_cli, "git_sha", lambda: "abc1234")
    monkeypatch.setattr(
        run_cli,
        "load_golden",
        lambda: [
            GoldenRecord(
                id="q1", question="What is alpha?", category="answerable", expected="alpha"
            )
        ],
    )
    monkeypatch.setattr(calibration, "load_labels", lambda: [])
    monkeypatch.setattr(calibration, "agreement", lambda labels, judge: 1.0)
    ledger_file = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(
        run_cli,
        "append_entry",
        lambda metrics, **kw: ledger.append_entry(metrics, path=ledger_file, **kw),
    )
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(eval_dir))
    monkeypatch.delenv("BALLAST_EVAL_STRICT_FRONTMATTER", raising=False)
    monkeypatch.delenv("BALLAST_EVAL_POLICY_PATH", raising=False)
    monkeypatch.setattr("sys.argv", ["run_cli"])

    outcome: Any = ("return", None)
    try:
        run_cli.main()
    except SystemExit as exc:
        outcome = ("exit", exc.code)
    except Exception as exc:
        outcome = ("raise", f"{type(exc).__name__}: {exc}")

    snap_after = _tree_snapshot(user_db)
    return outcome, observed, store_dirs, snap_before, snap_after


def test_deleted_document_not_retrieved_and_user_chroma_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome, observed, store_dirs, before, after = _run_chroma_cli_with_stand_in_eval(
        tmp_path,
        monkeypatch,
        seed_files={
            "a.md": "# A\n\nalpha context note\n",
            "b.md": "# B\n\nsecret beta fact marker\n",
        },
        eval_files={"a.md": "# A\n\nalpha context note\n"},
        query="secret beta fact marker",
    )
    last_ids = observed[-1] if observed else []
    assert last_ids and not any(
        cid.startswith("b#") for cid in last_ids
    ), f"deleted document chunk returned from store: {last_ids} outcome={outcome}"
    assert after == before, "user chroma database files changed during evaluation"
    user_db = (tmp_path / "user-chroma-db").resolve()
    assert store_dirs and all(d.resolve() != user_db for d in store_dirs)
    assert all(not d.is_relative_to(REPO_ROOT) for d in store_dirs)
    assert outcome[0] in {"return", "exit"}, outcome


def test_sentinel_in_user_chroma_never_reaches_eval_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome, observed, store_dirs, before, after = _run_chroma_cli_with_stand_in_eval(
        tmp_path,
        monkeypatch,
        seed_files={"sentinel.md": "# Vault\n\nsentinel vault marker zqx\n"},
        eval_files={"a.md": "# Alpha\n\nalpha allocation context note\n"},
        query="sentinel vault marker zqx",
    )
    last_ids = observed[-1] if observed else []
    assert last_ids and not any(
        cid.startswith("sentinel#") for cid in last_ids
    ), f"sentinel chunk from user database reached eval retrieval: {last_ids} outcome={outcome}"
    assert after == before, "user chroma database files modified during evaluation"
    user_db = (tmp_path / "user-chroma-db").resolve()
    assert store_dirs and all(d.resolve() != user_db for d in store_dirs)
    assert all(not d.is_relative_to(REPO_ROOT) for d in store_dirs)


def test_user_chroma_untouched_when_evaluation_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome, observed, store_dirs, before, after = _run_chroma_cli_with_stand_in_eval(
        tmp_path,
        monkeypatch,
        seed_files={"sentinel.md": "# Vault\n\nsentinel vault marker zqx\n"},
        eval_files={"a.md": "# Alpha\n\nalpha allocation context note\n"},
        query="sentinel vault marker zqx",
        raise_in_eval=True,
    )
    last_ids = observed[-1] if observed else []
    clean_hits = bool(last_ids) and not any(cid.startswith("sentinel#") for cid in last_ids)
    assert (
        outcome == ("raise", "RuntimeError: simulated mid-run evaluation failure") and clean_hits
    ), f"expected isolated store on failing run: outcome={outcome} hits={last_ids}"
    assert after == before, "user chroma database files changed on failing run"
    user_db = (tmp_path / "user-chroma-db").resolve()
    assert store_dirs and all(d.resolve() != user_db for d in store_dirs)


# ---------------------------------------------------------------------------
# Provider-scoped settings comparison tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("openai_value", ["gpt-5.4-mini", "gpt-6.1-terra", "gpt-6-luna"])
def test_claude_gate_ignores_unrelated_openai_model_env(
    openai_value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = Settings(_env_file=None, llm_provider="anthropic", embedder="hashing")
    md = fingerprint.run_metadata(s, create_registry(s))
    row: dict[str, Any] = {
        "sha": "deadbee",
        "timestamp": "2027-01-01T00:00:00+00:00",
        "metrics": _passing_metrics(),
        "intervals": {},
        "n": 89,
    }
    row.update(md)

    monkeypatch.setattr(gate, "read_history", lambda: [row])
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 0)
    monkeypatch.delenv("BALLAST_EVAL_GATE_ALLOW_STALE", raising=False)
    monkeypatch.delenv("BALLAST_EVAL_GATE_MAX_BEHIND", raising=False)
    monkeypatch.delenv("BALLAST_EVAL_GATE_PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", openai_value)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = gate.main(["--provider", "anthropic"])
    out = buf.getvalue()
    assert rc == 0, f"Claude gate refused unrelated OPENAI_MODEL={openai_value!r}: rc={rc} {out}"
    assert "openai_model" not in (row.get("answer_settings") or {}), row["answer_settings"]


def test_openai_gate_still_records_and_compares_openai_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s_mini = Settings(
        _env_file=None, llm_provider="openai", openai_model="gpt-5.4-mini", embedder="hashing"
    )
    md_mini = fingerprint.run_metadata(s_mini, create_registry(s_mini))
    assert md_mini["answer_settings"].get("openai_model") == "gpt-5.4-mini"
    row: dict[str, Any] = {
        "sha": "deadbee",
        "timestamp": "2027-01-01T00:00:00+00:00",
        "metrics": _passing_metrics(),
        "intervals": {},
        "n": 89,
    }
    row.update(md_mini)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LLM_PROVIDER", "openai")
        mp.setenv("OPENAI_MODEL", "gpt-5.4-mini")
        mp.delenv("BALLAST_EVAL_GATE_ALLOW_STALE", raising=False)
        mp.delenv("BALLAST_EVAL_GATE_PROVIDER", raising=False)
        mp.setattr(gate, "read_history", lambda: [row])
        mp.setattr(gate, "commits_behind", lambda sha: 0)
        mp.setattr(gate, "_fingerprint_matches", lambda recorded: True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc_match = gate.main(["--provider", "openai"])
    assert rc_match == 0, f"matching OpenAI override should pass gate, got {rc_match}"

    rc_default, out_default = _run_gate([row], argv=("--provider", "openai"))
    assert rc_default == 1
    assert "openai_model" in out_default or "generation" in out_default

    app = getattr(fingerprint, "SETTING_PROVIDER_APPLICABILITY", None)
    assert isinstance(app, dict)
    assert set(app.keys()) == set(Settings.model_fields.keys())
    assert app["openai_model"] == "openai"
    assert all(v == "all" for k, v in app.items() if k != "openai_model")


# ---------------------------------------------------------------------------
# Mid-run input change exit code and results consistency tests
# ---------------------------------------------------------------------------


def _run_with_optional_corpus_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    mutate: bool,
) -> tuple[int, str, list[dict[str, Any]], list[Path], dict[str, Any] | None]:
    docs = tmp_path / ("mut" if mutate else "clean") / "corpus"
    docs.mkdir(parents=True)
    doc_file = docs / "a.md"
    doc_file.write_bytes(b"# Alpha\n\nold answer body\n")

    ledger_file = tmp_path / ("mut-ledger.jsonl" if mutate else "clean-ledger.jsonl")
    results_dir = tmp_path / ("mut-results" if mutate else "clean-results")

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
        "load_golden",
        lambda: [
            GoldenRecord(
                id="q1", question="What is alpha?", category="answerable", expected="alpha"
            )
        ],
    )
    monkeypatch.setattr(
        run_cli,
        "append_entry",
        lambda metrics, **kw: ledger.append_entry(metrics, path=ledger_file, **kw),
    )
    monkeypatch.setattr(calibration, "load_labels", lambda: [])
    monkeypatch.setattr(calibration, "agreement", lambda labels, judge: 1.0)

    def fake_eval(records: Any, *, store: Any, **kwargs: Any) -> EvalResult:
        if mutate:
            doc_file.write_bytes(b"# Alpha\n\nbrand new answer written mid-run\n")
        return EvalResult(
            n=len(records),
            metrics=_passing_metrics(),
            intervals={},
            per_category={},
            cases=[],
        )

    monkeypatch.setattr(run_cli, "run_evaluation", fake_eval)
    monkeypatch.setattr("sys.argv", ["run_cli"])

    rc = 0
    try:
        run_cli.main()
    except SystemExit as exc:
        rc = int(exc.code or 0)
    except Exception as exc:
        rc = -1
        print(f"run raised {type(exc).__name__}: {exc}")
    out = capsys.readouterr().out
    rows = ledger.read_history(ledger_file)
    saved = sorted(results_dir.glob("*.json"))
    payload = json.loads(saved[0].read_text(encoding="utf-8")) if saved else None
    return rc, out, rows, saved, payload


def test_mid_run_corpus_edit_exits_one_with_results_and_no_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out, rows, saved, payload = _run_with_optional_corpus_edit(
        tmp_path, monkeypatch, capsys, mutate=True
    )
    assert rc == 1, f"expected exit 1 when inputs change mid-run, got rc={rc} out={out}"
    assert rows == []
    assert len(saved) == 1 and payload is not None
    assert isinstance(payload["metrics"], dict) and "cases" in payload
    assert payload["metrics"] == _passing_metrics()
    lowered = out.lower()
    assert "fingerprint" in lowered and "ledger" in out and "NOT written" in out


def test_unchanged_run_appends_ledger_and_keeps_summary_metrics_consistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out, rows, saved, payload = _run_with_optional_corpus_edit(
        tmp_path, monkeypatch, capsys, mutate=False
    )
    assert rc == 0
    assert len(rows) == 1
    assert len(saved) == 1 and payload is not None
    assert rows[0]["metrics"]["judge_agreement"] == 1.0
    assert payload["metrics"] == _passing_metrics()
    assert "  faithfulness_mean: 0.9800" in out


# ---------------------------------------------------------------------------
# Complete baseline selection tests
# ---------------------------------------------------------------------------


def test_incomplete_middle_row_not_used_as_comparison_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = Settings()
    md = fingerprint.run_metadata(s, create_registry(s))

    good_metrics = _passing_metrics()
    good_metrics["faithfulness_mean"] = 0.98
    damaged_metrics = dict(good_metrics)
    damaged_metrics.pop("faithfulness_mean")
    last_metrics = dict(good_metrics)
    last_metrics["faithfulness_mean"] = 0.5

    def make_row(sha: str, metrics: dict[str, float]) -> dict[str, Any]:
        row: dict[str, Any] = {
            "sha": sha,
            "timestamp": "2027-01-01T00:00:00+00:00",
            "metrics": metrics,
            "intervals": {},
            "n": 89,
        }
        row.update(md)
        return row

    entries = [
        make_row("aaa1111", good_metrics),
        make_row("bbb2222", damaged_metrics),
        make_row("ccc3333", last_metrics),
    ]
    monkeypatch.setattr(gate, "read_history", lambda: entries)
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 0)
    monkeypatch.delenv("BALLAST_EVAL_GATE_ALLOW_STALE", raising=False)
    monkeypatch.delenv("BALLAST_EVAL_GATE_MAX_BEHIND", raising=False)
    monkeypatch.delenv("BALLAST_EVAL_GATE_PROVIDER", raising=False)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = gate.main([])
    out = buf.getvalue()
    assert rc == 1, f"expected regression vs last complete baseline to fail, got rc={rc}: {out}"
    assert "faithfulness_mean" in out and "dropped" in out


def test_complete_baseline_rule_and_historical_baseline_role() -> None:
    complete_md = fingerprint.run_metadata(
        Settings(_env_file=None, embedder="hashing"), ModelRegistry()
    )
    base_entry: dict[str, Any] = {
        "sha": "deadbee",
        "provider": "anthropic",
        "metrics": _passing_metrics(),
        "n": 89,
    }
    base_entry.update(complete_md)
    assert gate._is_complete_baseline_entry(base_entry) is True
    for metric in gate.V2_REQUIRED_METRICS:
        broken = {**base_entry, "metrics": dict(base_entry["metrics"])}
        broken["metrics"].pop(metric)
        assert gate._is_complete_baseline_entry(broken) is False, metric

    for row in _real_rows():
        assert gate._is_complete_baseline_entry(row) is True


# ---------------------------------------------------------------------------
# Deterministic logical path ordering (also passes on pre-fix base)
# ---------------------------------------------------------------------------


def test_corpus_fingerprint_sorted_across_directory_listing_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = tmp_path / "docs"
    files = {
        "a.md": "# A\n\nalpha body\n",
        "z.txt": "zeta plain text\n",
        "b.MD": "# B\n\nbravo body\n",
        "sub/c.md": "# C\n\ncharlie body\n",
        "sub/deeper/d.txt": "delta nested plain text\n",
    }
    for rel, text in files.items():
        target = docs / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")

    s = Settings(_env_file=None, embedder="hashing")
    models = dict(DEFAULT_MODELS)
    fp0 = fingerprint.behavior_fingerprint(corpus_dir=docs, settings=s, models=models)
    cd0 = fingerprint.corpus_only_digest(docs)

    real_iterdir = Path.iterdir

    def make_reordered(mode: str) -> Any:
        def fake_iterdir(self: Path) -> Any:
            entries = list(real_iterdir(self))
            if str(self).startswith(str(docs)):
                if mode == "reversed":
                    entries = list(reversed(entries))
                elif mode == "rotated":
                    mid = max(1, len(entries) // 2)
                    entries = entries[mid:] + entries[:mid]
            return iter(entries)

        return fake_iterdir

    fps = [fp0]
    cds = [cd0]
    for mode in ("identity", "reversed", "rotated"):
        with monkeypatch.context() as mp:
            mp.setattr(Path, "iterdir", make_reordered(mode))
            fps.append(fingerprint.behavior_fingerprint(corpus_dir=docs, settings=s, models=models))
            cds.append(fingerprint.corpus_only_digest(docs))

    assert len(set(fps)) == 1, "behavior fingerprint varied with directory listing order"
    assert len(set(cds)) == 1, "corpus_only_digest varied with directory listing order"

    pre = fingerprint.behavior_preimage(corpus_dir=docs, settings=s, models=models)
    keys = [row[0] for row in pre["files"]]
    assert keys == sorted(keys) and len(keys) == len(set(keys))
    identity = str(pre["corpus_root_identity"])
    corpus_keys = [k for k in keys if k.startswith(identity + "/")]
    assert len(corpus_keys) == len(files)

    hooks_a = Settings(_env_file=None, pre_hooks=["size", "injection"])
    hooks_b = Settings(_env_file=None, pre_hooks=["injection", "size"])
    assert (
        fingerprint.answer_affecting_settings(hooks_a)["pre_hooks"]
        != fingerprint.answer_affecting_settings(hooks_b)["pre_hooks"]
    )
    assert fingerprint.behavior_fingerprint(
        settings=hooks_a, models=models
    ) != fingerprint.behavior_fingerprint(settings=hooks_b, models=models)


def test_base_url_env_not_recorded_or_hashed() -> None:
    s = Settings(_env_file=None, llm_provider="anthropic", embedder="hashing")
    md1 = fingerprint.run_metadata(s, create_registry(s))
    fp1 = fingerprint.behavior_fingerprint(settings=s)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ANTHROPIC_BASE_URL", "https://canary-anthropic.invalid/v1")
        mp.setenv("OPENAI_BASE_URL", "https://canary-openai.invalid/v1")
        s2 = Settings(_env_file=None, llm_provider="anthropic", embedder="hashing")
        md2 = fingerprint.run_metadata(s2, create_registry(s2))
        fp2 = fingerprint.behavior_fingerprint(settings=s2)
    assert json.dumps(md1) == json.dumps(md2)
    assert fp1 == fp2
    assert not [k for k in Settings.model_fields if "base_url" in k or "endpoint" in k]
