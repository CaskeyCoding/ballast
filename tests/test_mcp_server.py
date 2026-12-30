"""Tests for the pure-stdlib JSON-RPC 2.0 stdio MCP server (`ballast.mcp.server`)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ballast.core.corpus import Document
from ballast.core.epistemic import DEFAULT_CORPUS_DIR, CorpusIndex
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
    assert payload["corpus_dir"] == str(tmp_path.resolve())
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
    assert Path(search_out["corpus_dir"]).name == "corpus"

    # Verify ballast_ask offline structured guidance (no crash, no network)
    ask_out = json.loads(parsed[4]["result"]["content"][0]["text"])
    assert ask_out["offline"] is True
    assert ask_out["error"] == "offline_mode_no_provider"
    assert ask_out["provenance"]["grade"] == "ABSTAINED"
