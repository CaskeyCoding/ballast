"""Tests for configurable PolicyGuard, validation errors, wheel-safe resource fallback, compose."""

from __future__ import annotations

from pathlib import Path

import pytest

from ballast.core.config import ModelRegistry, Settings
from ballast.core.testing import FakeLLMClient
from ballast.gateway import policy as policy_mod
from ballast.gateway.compose import HookContext, compose_post
from ballast.gateway.policy import PolicyGuard, load_rules
from ballast.gateway.types import Answer, Request

_REQ = Request("What is our vendor policy?")
_CIT = {
    "title": "Handbook",
    "source": "local",
    "url": "local:handbook.txt",
    "chunk_id": "handbook#0",
}


def _ctx(policy_path: Path | str | None = None) -> HookContext:
    return HookContext(
        FakeLLMClient([]),
        ModelRegistry(),
        Settings(_env_file=None),  # type: ignore[call-arg]
        policy_path=policy_path,
    )


def test_custom_policy_yaml_blocks_custom_forbidden_phrases(tmp_path: Path) -> None:
    custom = tmp_path / "custom_policy.yaml"
    custom.write_text(
        "rules:\n"
        "  - name: must-cite\n"
        "    type: require_citation\n"
        "    message: citations are mandatory\n"
        "  - name: no-codename-leak\n"
        "    type: forbid_patterns\n"
        "    message: internal codenames may not be disclosed\n"
        "    patterns:\n"
        "      - 'project\\s+aurora'\n"
        "      - 'unannounced\\s+pricing'\n",
        encoding="utf-8",
    )

    # Accepts both Path and str
    for path_arg in (custom, str(custom)):
        guard = PolicyGuard.from_yaml(path_arg)
        blocked = guard.check(_REQ, Answer("Project Aurora launches next quarter.", [_CIT]))
        assert blocked.action == "block"
        assert blocked.rule == "policy:no-codename-leak"
        assert "internal codenames" in blocked.reason

        allowed = guard.check(_REQ, Answer("Standard releases follow the handbook.", [_CIT]))
        assert allowed.action == "allow"


def test_from_rules_validates_and_enforces() -> None:
    guard = PolicyGuard.from_rules(
        [
            {
                "name": "no-guarantees",
                "type": "forbid_patterns",
                "message": "do not promise guaranteed returns",
                "patterns": [r"guaranteed\s+returns"],
            }
        ]
    )
    assert len(guard.rules) == 1
    res = guard.check(_REQ, Answer("We offer guaranteed returns every year.", [_CIT]))
    assert res.action == "block"
    assert res.rule == "policy:no-guarantees"


def test_missing_explicit_policy_path_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError, match="policy file not found"):
        PolicyGuard.from_yaml(missing)


@pytest.mark.parametrize(
    ("yaml_text", "match"),
    [
        ("rules: [unterminated", "invalid policy YAML"),
        ("- just\n- a\n- list\n", "must be a mapping"),
        ("rules: not-a-list\n", "'rules' must be a list"),
        ("rules:\n  - not-a-mapping\n", "must be a mapping"),
        ("rules:\n  - type: require_citation\n", "missing a non-empty 'name'"),
        ("rules:\n  - name: bad\n    type: unknown_kind\n", "unknown type"),
        ("rules:\n  - name: empty-forbid\n    type: forbid_patterns\n", "non-empty 'patterns'"),
        (
            "rules:\n  - name: bad-regex\n    type: forbid_patterns\n    patterns: ['[unclosed']\n",
            "invalid regex",
        ),
        (
            "rules:\n  - name: cite-with-pat\n    type: require_citation\n    patterns: ['foo']\n",
            "must not define 'patterns'",
        ),
    ],
)
def test_malformed_policy_yaml_raises_clear_validation_error(
    tmp_path: Path, yaml_text: str, match: str
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_rules(bad)


@pytest.mark.parametrize(
    "yaml_text",
    [
        "",
        "# comment only\n",
        "rules:\n",
        "rule:\n  - name: x\n    type: require_citation\n",
        "Rules:\n  - name: x\n    type: require_citation\n",
        "policies:\n  - name: x\n    type: require_citation\n",
    ],
)
def test_missing_or_empty_rules_key_raises_value_error(tmp_path: Path, yaml_text: str) -> None:
    bad = tmp_path / "invalid_policy.yaml"
    bad.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError, match="'rules' must be a list"):
        load_rules(bad)


def test_explicit_empty_rules_list_is_valid(tmp_path: Path) -> None:
    empty = tmp_path / "empty_rules.yaml"
    empty.write_text("rules: []\n", encoding="utf-8")
    guard = PolicyGuard.from_yaml(empty)
    assert guard.rules == ()
    assert guard.check(_REQ, Answer("Uncited answer.", [])).action == "allow"


def test_importlib_resources_fallback_loads_default_policy_when_direct_path_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    absent_path = tmp_path / "nonexistent_policy.yaml"
    monkeypatch.setattr(policy_mod, "DEFAULT_POLICY", absent_path)
    assert not policy_mod.DEFAULT_POLICY.is_file()

    guard = PolicyGuard.from_yaml()
    assert len(guard.rules) >= 2
    assert guard.check(_REQ, Answer("Uncited claim.", [])).rule == "policy:always-cite-sources"
    assert guard.check(_REQ, Answer("You should buy AAPL right now.", [_CIT])).action == "block"


def test_compose_post_threads_custom_policy_path_without_mutating_defaults(
    tmp_path: Path,
) -> None:
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "rules:\n"
        "  - name: no-pineapple\n"
        "    type: forbid_patterns\n"
        "    message: pineapple phrase is disallowed\n"
        "    patterns: ['secret pineapple']\n",
        encoding="utf-8",
    )

    default_before = policy_mod.DEFAULT_POLICY

    # 1. Via HookContext.policy_path
    hooks_from_ctx = compose_post(["policy"], _ctx(policy_path=custom))
    res_ctx = hooks_from_ctx[0].check(_REQ, Answer("Here is the secret pineapple.", [_CIT]))
    assert res_ctx.action == "block"
    assert res_ctx.rule == "policy:no-pineapple"

    # 2. Via compose_post(..., policy_path=...) without mutating ctx or defaults
    base_ctx = _ctx()
    hooks_override = compose_post(["policy"], base_ctx, policy_path=custom)
    res_override = hooks_override[0].check(_REQ, Answer("Here is the secret pineapple.", [_CIT]))
    assert res_override.action == "block"
    assert base_ctx.policy_path is None
    assert policy_mod.DEFAULT_POLICY == default_before

    # 3. Default compose still uses default policy (allows "secret pineapple" when cited)
    hooks_default = compose_post(["policy"], base_ctx)
    assert (
        hooks_default[0].check(_REQ, Answer("Here is the secret pineapple.", [_CIT])).action
        == "allow"
    )


_RULE = "rules:\n  - name: no-aurora\n    type: forbid_patterns\n    patterns: ['aurora']\n"


@pytest.mark.parametrize(
    ("yaml_text", "error"),
    [
        (_RULE + "rules: []\n", "repeated field 'rules'"),
        (_RULE + "    patterns: ['other']\n", "repeated field 'patterns'"),
        (_RULE + "    pattern: 'pricing'\n", "unknown field 'pattern'"),
        (_RULE + "extra: 1\n", "unknown field 'extra'"),
        (
            "rules:\n  - name: cite\n    type: require_citation\n    pattern: 'x'\n",
            "unknown field 'pattern'",
        ),
    ],
)
def test_repeated_and_unknown_policy_fields_are_refused(
    tmp_path: Path, yaml_text: str, error: str
) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_rules(path)


def test_a_policy_may_reuse_a_rule_through_a_yaml_anchor(tmp_path: Path) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text(
        "rules:\n  - &base {name: one, type: forbid_patterns, patterns: [aurora]}\n"
        "  - {<<: *base, name: two}\n",
        encoding="utf-8",
    )
    assert [rule.name for rule in load_rules(path)] == ["one", "two"]
