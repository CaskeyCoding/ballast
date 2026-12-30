"""Tests for the pure-stdlib JSON-RPC 2.0 stdio MCP server (`ballast.mcp.server`)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from ballast.core.config import ModelRegistry
from ballast.core.corpus import Document
from ballast.core.epistemic import DEFAULT_CORPUS_DIR, CorpusIndex
from ballast.core.testing import FakeLLMClient
from ballast.gateway.types import Answer
from ballast.mcp.server import (
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    BallastMCPServer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _offline_env() -> dict[str, str]:
    env = dict(os.environ)
    for var in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_PROFILE",
    ):
        env.pop(var, None)
    src_path = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    return env


def test_mcp_server_uses_only_stdlib_and_ballast() -> None:
    module_path = REPO_ROOT / "src" / "ballast" / "mcp" / "server.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    stdlib = sys.stdlib_module_names
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    disallowed = imported_roots - stdlib - {"ballast"}
    assert disallowed == set(), f"unexpected third-party imports in mcp/server.py: {disallowed}"


def test_mcp_protocol_dispatch_and_error_codes() -> None:
    server = BallastMCPServer(offline=True)

    init = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
    )
    assert init is not None
    assert init["result"]["serverInfo"]["name"] == "ballast-mcp"
    assert init["result"]["protocolVersion"] == "2024-11-05"

    # Notification produces no response.
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    ping = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping == {"jsonrpc": "2.0", "id": 2, "result": {}}

    listed = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert listed is not None
    names = [t["name"] for t in listed["result"]["tools"]]
    assert names == ["ballast_guard", "ballast_search", "ballast_ask"]

    unknown = server.handle_message({"jsonrpc": "2.0", "id": 4, "method": "nonexistent/method"})
    assert unknown is not None
    assert unknown["error"]["code"] == METHOD_NOT_FOUND

    bad_call = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "unknown_tool", "arguments": {}},
        }
    )
    assert bad_call is not None
    assert bad_call["error"]["code"] == INVALID_PARAMS


def test_mcp_ballast_guard_input_and_output_modes() -> None:
    server = BallastMCPServer(offline=True)

    # PII redaction mode (default)
    res_pii = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "ballast_guard",
                "arguments": {"text": "Email alice@example.com about ETFs"},
            },
        }
    )
    assert res_pii is not None
    payload = res_pii["result"]["structuredContent"]
    assert payload["blocked"] is False
    assert payload["redacted_text"] == "Email [REDACTED_EMAIL] about ETFs"
    assert any(a["hook"] == "pii" and a["action"] == "modify" for a in payload["audit"])

    # Output policy must-cite block
    res_out = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "ballast_guard",
                "arguments": {
                    "text": "Index funds track a market index.",
                    "stage": "output",
                    "citations": [],
                },
            },
        }
    )
    assert res_out is not None
    out_payload = res_out["result"]["structuredContent"]
    assert out_payload["blocked"] is True
    assert any(a["rule"] == "policy:always-cite-sources" for a in out_payload["audit"])


def test_mcp_ballast_search_custom_corpus(tmp_path: Path) -> None:
    (tmp_path / "bonds.md").write_text(
        "# Municipal Bonds\n\nMunicipal bonds often provide tax-exempt interest income.\n",
        encoding="utf-8",
    )
    (tmp_path / "stocks.md").write_text(
        "# Index Funds\n\nBroad index funds offer low expense ratios and diversification.\n",
        encoding="utf-8",
    )
    server = BallastMCPServer(corpus_dir=tmp_path, offline=True)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "ballast_search",
                "arguments": {
                    "query": "tax-exempt municipal bonds",
                    "k": 2,
                    "budget_tokens": 300,
                },
            },
        }
    )
    assert resp is not None
    payload = resp["result"]["structuredContent"]
    assert payload["corpus_dir"] == "."
    assert str(tmp_path) not in json.dumps(payload)
    assert payload["token_estimate"] > 0
    assert len(payload["chunks"]) >= 1
    assert any("bonds" in c["chunk_id"] for c in payload["chunks"])
    assert all("file://" not in c["url"] for c in payload["chunks"])
    assert any(c["url"] == "local:bonds.md" for c in payload["chunks"])


def test_mcp_ballast_search_user_corpus_txt_and_md_local_urls(tmp_path: Path) -> None:
    ops_dir = tmp_path / "ops"
    ops_dir.mkdir()
    (ops_dir / "pager_runbook.txt").write_text(
        "Pager escalation runbook: acknowledge Sev1 alerts within five minutes "
        "and page primary oncall.\n",
        encoding="utf-8",
    )
    (tmp_path / "release_notes.md").write_text(
        "# Release Notes\n\nVersion 2.4 introduces canary rollback checkpoints "
        "and latency budgets.\n",
        encoding="utf-8",
    )

    server = BallastMCPServer(corpus_dir=tmp_path, offline=True)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "ballast_search",
                "arguments": {
                    "query": "pager escalation runbook; release notes canary rollback",
                    "k": 4,
                    "budget_tokens": 500,
                },
            },
        }
    )
    assert resp is not None
    payload = resp["result"]["structuredContent"]
    urls = {c["url"] for c in payload["chunks"]}
    assert "local:ops/pager_runbook.txt" in urls
    assert "local:release_notes.md" in urls
    assert "file://" not in json.dumps(payload)

    by_url = {c["url"]: c for c in payload["chunks"]}
    assert by_url["local:ops/pager_runbook.txt"]["title"] == "Pager Runbook"
    assert by_url["local:ops/pager_runbook.txt"]["source"] == "local"
    assert by_url["local:release_notes.md"]["title"] == "Release Notes"
    assert by_url["local:release_notes.md"]["source"] == "local"


def test_mcp_subprocess_stdio_user_corpus_txt_and_md(tmp_path: Path) -> None:
    ops_dir = tmp_path / "ops"
    ops_dir.mkdir()
    (ops_dir / "pager_runbook.txt").write_text(
        "Pager escalation runbook: acknowledge Sev1 alerts within five minutes "
        "and page primary oncall.\n",
        encoding="utf-8",
    )
    (tmp_path / "release_notes.md").write_text(
        "# Release Notes\n\nVersion 2.4 introduces canary rollback checkpoints "
        "and latency budgets.\n",
        encoding="utf-8",
    )

    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "ballast_search",
                "arguments": {
                    "query": "pager escalation runbook; release notes canary rollback",
                    "k": 4,
                    "budget_tokens": 500,
                },
            },
        },
    ]
    stdin_payload = "\n".join(json.dumps(m) for m in messages) + "\n"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ballast.mcp.server",
            "--offline",
            "--corpus",
            str(tmp_path),
        ],
        input=stdin_payload,
        capture_output=True,
        text=True,
        env=_offline_env(),
        check=False,
        timeout=60,
    )

    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    assert "file://" not in proc.stdout
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    search_out = json.loads(parsed[1]["result"]["content"][0]["text"])
    urls = {c["url"] for c in search_out["chunks"]}
    assert "local:ops/pager_runbook.txt" in urls
    assert "local:release_notes.md" in urls


def test_mcp_delegates_to_load_corpus_when_strict_frontmatter_supported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ballast.core.corpus as corpus_mod

    (tmp_path / "note.txt").write_text("Delegated corpus body.\n", encoding="utf-8")
    seen: list[Path] = []

    def _fake_load_corpus(
        corpus_dir: Path, *, strict_frontmatter: bool | None = None
    ) -> list[Document]:
        seen.append(corpus_dir)
        return [
            Document(
                title="Note",
                source="local",
                url="local:note.txt",
                published="undated",
                body="Delegated corpus body.",
                path=tmp_path / "note.txt",
            )
        ]

    monkeypatch.setattr(corpus_mod, "load_corpus", _fake_load_corpus)
    server = BallastMCPServer(corpus_dir=tmp_path, offline=True)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "ballast_search",
                "arguments": {"query": "delegated corpus", "k": 2},
            },
        }
    )
    assert resp is not None
    assert seen == [tmp_path.resolve()]
    chunks = resp["result"]["structuredContent"]["chunks"]
    assert [c["url"] for c in chunks] == ["local:note.txt"]


def test_mcp_ballast_ask_with_injected_handler_and_provenance() -> None:
    idx = CorpusIndex.from_corpus_dir(DEFAULT_CORPUS_DIR)
    real_cid = sorted(idx.chunk_ids)[0]

    def _handler(q: str, c: str | None) -> Answer:
        return Answer(
            text="Diversification reduces unsystematic risk [1].",
            citations=[
                {
                    "title": "Diversification",
                    "source": "corpus",
                    "url": "https://example.com",
                    "chunk_id": real_cid,
                }
            ],
        )

    server = BallastMCPServer(offline=True, ask_handler=_handler)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 30,
            "method": "tools/call",
            "params": {
                "name": "ballast_ask",
                "arguments": {
                    "question": "What is diversification?",
                    "include_provenance": True,
                },
            },
        }
    )
    assert resp is not None
    payload = resp["result"]["structuredContent"]
    assert payload["blocked"] is False
    assert "Diversification reduces unsystematic risk" in payload["answer"]
    assert payload["provenance"] is not None
    assert payload["provenance"]["grade"] == "CITED_FACT"
    assert real_cid in payload["provenance"]["evidence_chunk_ids"]


def test_mcp_subprocess_stdio_jsonrpc_offline_session() -> None:
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest-client", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "ballast_guard",
                "arguments": {
                    "text": "My email is jane@example.com, explain diversification",
                    "stage": "input",
                    "pii_mode": "redact",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "ballast_search",
                "arguments": {
                    "query": "diversification and index funds",
                    "k": 3,
                    "budget_tokens": 400,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "ballast_ask",
                "arguments": {
                    "question": "What is diversification?",
                    "include_provenance": True,
                },
            },
        },
    ]
    stdin_payload = "\n".join(json.dumps(m) for m in messages) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "ballast.mcp.server", "--offline"],
        input=stdin_payload,
        capture_output=True,
        text=True,
        env=_offline_env(),
        check=False,
        timeout=60,
    )

    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    # 5 requests + 1 notification -> exactly 5 JSON-RPC responses on stdout.
    assert len(lines) == 5, f"unexpected stdout lines: {lines}"
    parsed = [json.loads(line) for line in lines]
    assert [msg["id"] for msg in parsed] == [1, 2, 3, 4, 5]
    assert all(msg["jsonrpc"] == "2.0" and "result" in msg for msg in parsed)

    # Verify initialize
    assert parsed[0]["result"]["serverInfo"]["name"] == "ballast-mcp"

    # Verify tools/list
    tool_names = [t["name"] for t in parsed[1]["result"]["tools"]]
    assert tool_names == ["ballast_guard", "ballast_search", "ballast_ask"]

    # Verify ballast_guard
    guard_out = json.loads(parsed[2]["result"]["content"][0]["text"])
    assert guard_out["blocked"] is False
    assert guard_out["redacted_text"] == "My email is [REDACTED_EMAIL], explain diversification"

    # Verify ballast_search
    search_out = json.loads(parsed[3]["result"]["content"][0]["text"])
    assert len(search_out["chunks"]) >= 1
    assert search_out["token_estimate"] > 0
    assert search_out["corpus_dir"] == "."
    assert str(REPO_ROOT) not in proc.stdout

    # Verify ballast_ask offline structured guidance (no crash, no network)
    ask_out = json.loads(parsed[4]["result"]["content"][0]["text"])
    assert ask_out["offline"] is True
    assert ask_out["error"] == "offline_mode_no_provider"
    assert ask_out["provenance"]["grade"] == "ABSTAINED"


def test_mcp_f01_corpus_dir_confinement_rejects_escape_and_leaks_no_host_paths(
    tmp_path: Path,
) -> None:
    base_root = tmp_path / "corpus_root"
    nested = base_root / "nested"
    outside = tmp_path / "outside_secret"
    nested.mkdir(parents=True)
    outside.mkdir(parents=True)

    (base_root / "root_doc.md").write_text(
        "# Root Guide\n\nRoot corpus information about diversification.\n",
        encoding="utf-8",
    )
    (nested / "nested_doc.md").write_text(
        "# Nested Guide\n\nNested corpus details on municipal bonds.\n",
        encoding="utf-8",
    )
    (outside / "secret.md").write_text(
        "# Secret Outside\n\nConfidential outside canary token XYZ987.\n",
        encoding="utf-8",
    )

    server = BallastMCPServer(corpus_dir=base_root, offline=True)

    # 1. Default root returns "." and leaks zero host paths.
    root_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 100,
            "method": "tools/call",
            "params": {"name": "ballast_search", "arguments": {"query": "diversification"}},
        }
    )
    assert root_resp is not None
    assert root_resp["result"]["structuredContent"]["corpus_dir"] == "."
    assert str(tmp_path) not in json.dumps(root_resp)

    # 2. Valid nested subdirectory returns relative POSIX label and leaks zero host paths.
    nested_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": {
                "name": "ballast_search",
                "arguments": {"query": "municipal bonds", "corpus_dir": "nested"},
            },
        }
    )
    assert nested_resp is not None
    assert nested_resp["result"]["structuredContent"]["corpus_dir"] == "nested"
    assert str(tmp_path) not in json.dumps(nested_resp)

    # 3. Absolute path outside base_root is rejected with zero host path in error.
    abs_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 102,
            "method": "tools/call",
            "params": {
                "name": "ballast_search",
                "arguments": {"query": "canary", "corpus_dir": str(outside)},
            },
        }
    )
    assert abs_resp is not None
    assert abs_resp["error"]["code"] == INVALID_PARAMS
    assert str(tmp_path) not in abs_resp["error"]["message"]
    assert str(outside) not in abs_resp["error"]["message"]

    # 4. Parent traversal ("../outside_secret") is rejected with zero host path in error.
    trav_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 103,
            "method": "tools/call",
            "params": {
                "name": "ballast_search",
                "arguments": {"query": "canary", "corpus_dir": "../outside_secret"},
            },
        }
    )
    assert trav_resp is not None
    assert trav_resp["error"]["code"] == INVALID_PARAMS
    assert str(tmp_path) not in trav_resp["error"]["message"]

    # 5. Windows directory junction (or POSIX symlink) pointing outside base_root is rejected
    #    both as corpus_dir override and during file enumeration.
    junction = base_root / "escape_link"
    if sys.platform == "win32":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
            capture_output=True,
            text=True,
            check=True,
        )
    else:
        junction.symlink_to(outside, target_is_directory=True)

    try:
        junc_override_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 104,
                "method": "tools/call",
                "params": {
                    "name": "ballast_search",
                    "arguments": {"query": "canary", "corpus_dir": "escape_link"},
                },
            }
        )
        assert junc_override_resp is not None
        assert junc_override_resp["error"]["code"] == INVALID_PARAMS
        assert str(tmp_path) not in junc_override_resp["error"]["message"]

        # Fresh server enumerating base_root must skip files inside the escaping junction.
        fresh_server = BallastMCPServer(corpus_dir=base_root, offline=True)
        enum_resp = fresh_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 105,
                "method": "tools/call",
                "params": {"name": "ballast_search", "arguments": {"query": "XYZ987", "k": 5}},
            }
        )
        assert enum_resp is not None
        chunks = enum_resp["result"]["structuredContent"]["chunks"]
        assert all("XYZ987" not in c["text"] for c in chunks)
        assert str(tmp_path) not in json.dumps(enum_resp)
    finally:
        if junction.exists() or junction.is_symlink():
            if sys.platform == "win32":
                subprocess.run(
                    ["cmd", "/c", "rmdir", str(junction)],
                    capture_output=True,
                    check=False,
                )
            else:
                junction.unlink(missing_ok=True)


def test_mcp_f01_skips_monkeypatched_out_of_tree_file_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_root = tmp_path / "corpus"
    outside = tmp_path / "outside"
    base_root.mkdir()
    outside.mkdir()
    inside_doc = base_root / "inside.md"
    escaped_doc = base_root / "escaped.md"
    outside_target = outside / "secret.md"
    inside_doc.write_text("# Safe\n\nSafe corpus entry about bonds.\n", encoding="utf-8")
    escaped_doc.write_text("# Escaped\n\nLeaked token ESCAPE_MARKER_42.\n", encoding="utf-8")
    outside_target.write_text("# Outside\n\nLeaked token ESCAPE_MARKER_42.\n", encoding="utf-8")

    orig_resolve = Path.resolve

    def _patched_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "escaped.md":
            return orig_resolve(outside_target, strict=strict)
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _patched_resolve)

    server = BallastMCPServer(corpus_dir=base_root, offline=True)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 106,
            "method": "tools/call",
            "params": {
                "name": "ballast_search",
                "arguments": {"query": "ESCAPE_MARKER_42 bonds", "k": 4},
            },
        }
    )
    assert resp is not None
    chunks = resp["result"]["structuredContent"]["chunks"]
    assert any(c["url"] == "local:inside.md" for c in chunks)
    assert all("ESCAPE_MARKER_42" not in c["text"] for c in chunks)
    assert all("escaped.md" not in c["url"] for c in chunks)


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_mcp_f02_standalone_rejects_non_anthropic_before_claude_client(
    provider: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ballast.core.config as config_mod
    import ballast.core.llm as llm_mod

    (tmp_path / "doc.md").write_text("# Doc\n\nDiversification spreads risk.\n", encoding="utf-8")
    monkeypatch.setenv("LLM_PROVIDER", provider)
    # Simulate standalone environment where ballast.core.providers is absent.
    monkeypatch.setitem(sys.modules, "ballast.core.providers", None)  # type: ignore[arg-type]

    def _fail_claude(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ClaudeClient must never be instantiated for non-anthropic providers")

    def _fail_secret(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("Secret resolution must never run for unsupported standalone provider")

    monkeypatch.setattr(llm_mod, "ClaudeClient", _fail_claude)
    monkeypatch.setattr(config_mod, "fetch_secret", _fail_secret)

    server = BallastMCPServer(corpus_dir=tmp_path, offline=False)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 201,
            "method": "tools/call",
            "params": {
                "name": "ballast_ask",
                "arguments": {"question": "What is diversification?"},
            },
        }
    )
    assert resp is not None
    assert "error" in resp
    assert resp["error"]["code"] == INVALID_PARAMS
    assert "unsupported provider without ballast.core.providers" in resp["error"]["message"]


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_mcp_f02_routes_via_synthetic_providers_module(
    provider: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ballast.core.config as config_mod
    import ballast.core.llm as llm_mod

    (tmp_path / "doc.md").write_text(
        "# Diversification\n\nDiversification reduces single-company risk.\n",
        encoding="utf-8",
    )
    if provider == "gemini":
        # Forward-compatibility check: synthetic Settings carrying a future provider value.
        real_settings = config_mod.Settings(_env_file=None)  # type: ignore[call-arg]
        stub_settings = types.SimpleNamespace(
            llm_provider="gemini",
            run_budget_usd=real_settings.run_budget_usd,
            retrieval=real_settings.retrieval,
            retrieval_budget_tokens=real_settings.retrieval_budget_tokens,
            retrieval_pool=real_settings.retrieval_pool,
            query_transform=real_settings.query_transform,
            rerank=real_settings.rerank,
            max_retries=real_settings.max_retries,
            generation_prompt=real_settings.generation_prompt,
            context_budget_tokens=real_settings.context_budget_tokens,
        )
        monkeypatch.setattr(config_mod, "Settings", lambda: stub_settings)
    else:
        monkeypatch.setenv("LLM_PROVIDER", provider)

    def _fail_claude(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ClaudeClient must not be used when ballast.core.providers exists")

    monkeypatch.setattr(llm_mod, "ClaudeClient", _fail_claude)

    seen: list[str] = []
    fake_mod = types.ModuleType("ballast.core.providers")

    def _create_client(settings: Any) -> FakeLLMClient:
        seen.append(f"client:{settings.llm_provider}")
        return FakeLLMClient(
            [
                '{"relevant_indices": [0]}',
                "Diversification reduces single-company risk [1].",
                '{"grounded": true, "relevant": true, "reason": "supported"}',
            ]
        )

    def _create_registry(settings: Any) -> ModelRegistry:
        seen.append(f"registry:{settings.llm_provider}")
        return ModelRegistry()

    fake_mod.create_client = _create_client  # type: ignore[attr-defined]
    fake_mod.create_registry = _create_registry  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ballast.core.providers", fake_mod)

    server = BallastMCPServer(corpus_dir=tmp_path, offline=False)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 202,
            "method": "tools/call",
            "params": {
                "name": "ballast_ask",
                "arguments": {"question": "What is diversification?"},
            },
        }
    )
    assert resp is not None
    assert "result" in resp
    payload = resp["result"]["structuredContent"]
    assert payload["blocked"] is False
    assert "Diversification reduces single-company risk" in payload["answer"]
    assert seen == [f"client:{provider}", f"registry:{provider}"]


def test_mcp_f02_online_ask_bounds_and_forwards_k(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for idx in range(5):
        (tmp_path / f"topic_{idx}.md").write_text(
            f"# Topic {idx}\n\nDiversification portfolio note number {idx} with index funds.\n",
            encoding="utf-8",
        )

    fake_mod = types.ModuleType("ballast.core.providers")

    def _create_client(settings: Any) -> FakeLLMClient:
        return FakeLLMClient(
            [
                '{"relevant_indices": [0, 1, 2, 3, 4]}',
                "Grounded answer [1].",
                '{"grounded": true, "relevant": true, "reason": "ok"}',
            ]
        )

    fake_mod.create_client = _create_client  # type: ignore[attr-defined]
    fake_mod.create_registry = lambda _settings: ModelRegistry()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ballast.core.providers", fake_mod)

    server = BallastMCPServer(corpus_dir=tmp_path, offline=False)

    # Out-of-bounds k rejected cleanly for both ballast_ask and ballast_search.
    for tool_name, arg_key in (("ballast_ask", "question"), ("ballast_search", "query")):
        for bad_k in (0, 999):
            err = server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 203,
                    "method": "tools/call",
                    "params": {
                        "name": tool_name,
                        "arguments": {arg_key: "diversification", "k": bad_k},
                    },
                }
            )
            assert err is not None
            assert err["error"]["code"] == INVALID_PARAMS

    resp_k2 = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 204,
            "method": "tools/call",
            "params": {
                "name": "ballast_ask",
                "arguments": {"question": "diversification index funds", "k": 2},
            },
        }
    )
    resp_k4 = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 205,
            "method": "tools/call",
            "params": {
                "name": "ballast_ask",
                "arguments": {"question": "diversification index funds", "k": 4},
            },
        }
    )
    assert resp_k2 is not None and resp_k4 is not None
    cits_k2 = resp_k2["result"]["structuredContent"]["citations"]
    cits_k4 = resp_k4["result"]["structuredContent"]["citations"]
    assert len(cits_k2) == 2
    assert len(cits_k4) == 4
