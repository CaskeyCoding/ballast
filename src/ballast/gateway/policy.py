"""The policy engine: declarative YAML rules enforced as a post-hook (the configurable layer).

This is the distinguishing feature of Project 2. Rules live in policy.yaml; adding or editing one
needs no code change. Supported rule types: require_citation (must-cite, GW-10) and forbid_patterns
(prohibited advice, GW-11). A violating answer is blocked to a safe fallback.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from ballast.gateway.fallback import INSUFFICIENT
from ballast.gateway.types import Answer, HookResult, Request

DEFAULT_POLICY = Path(__file__).resolve().parent / "policy.yaml"
_VALID_TYPES = {"require_citation", "forbid_patterns"}
_RULE_FIELDS = ("name", "type", "message", "patterns")


class _PolicyLoader(yaml.SafeLoader):
    """Reads YAML safely, but refuses a repeated field instead of keeping only the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[str] = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                if key.value in seen:
                    raise yaml.constructor.ConstructorError(
                        None, None, f"repeated field {key.value!r}", key.start_mark
                    )
                seen.add(key.value)
        return super().construct_mapping(node, deep=deep)


def _refuse_unknown_fields(raw: Mapping[Any, Any], allowed: Sequence[str], where: str) -> None:
    for field_name in raw:
        if field_name not in allowed:
            raise ValueError(
                f"{where} has unknown field {field_name!r}; use only {', '.join(allowed)}"
            )


@dataclass
class PolicyRule:
    name: str
    type: str
    message: str
    patterns: list[re.Pattern[str]] = field(default_factory=list)


def _is_refusal(text: str) -> bool:
    return text.strip() == INSUFFICIENT


def _read_policy_text(path: Path | str | None = None) -> tuple[str, str]:
    """Read policy YAML text from an explicit path, default file, or packaged resource fallback."""
    if path is not None:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"policy file not found: {target}")
        return target.read_text(encoding="utf-8"), str(target)

    if DEFAULT_POLICY.is_file():
        return DEFAULT_POLICY.read_text(encoding="utf-8"), str(DEFAULT_POLICY)

    try:
        resource = resources.files("ballast.gateway").joinpath("policy.yaml")
        return resource.read_text(encoding="utf-8"), "ballast.gateway/policy.yaml"
    except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
        raise FileNotFoundError(
            f"default policy file not found at {DEFAULT_POLICY} or in package resources"
        ) from exc


def parse_rules(
    raw_rules: Sequence[PolicyRule | Mapping[str, Any]],
    *,
    source: str = "<rules>",
) -> list[PolicyRule]:
    """Validate and compile a sequence of rule mappings or `PolicyRule` instances."""
    rules: list[PolicyRule] = []
    for idx, raw in enumerate(raw_rules):
        if isinstance(raw, PolicyRule):
            if not raw.name or not raw.name.strip():
                raise ValueError(f"policy rule at index {idx} ({source}) is missing 'name'")
            if raw.type not in _VALID_TYPES:
                raise ValueError(f"policy rule {raw.name!r} has unknown type {raw.type!r}")
            if raw.type == "forbid_patterns" and not raw.patterns:
                raise ValueError(
                    f"policy rule {raw.name!r} of type 'forbid_patterns' requires at least "
                    "one pattern"
                )
            rules.append(raw)
            continue

        if not isinstance(raw, Mapping):
            raise ValueError(f"policy rule at index {idx} ({source}) must be a mapping")

        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"policy rule at index {idx} ({source}) is missing a non-empty 'name'")

        rule_type = raw.get("type")
        if not isinstance(rule_type, str) or rule_type not in _VALID_TYPES:
            raise ValueError(f"policy rule {name!r} has unknown type {rule_type!r}")
        _refuse_unknown_fields(raw, _RULE_FIELDS, f"policy rule {name!r}")

        raw_message = raw.get("message", name)
        if not isinstance(raw_message, str) or not raw_message.strip():
            raise ValueError(f"policy rule {name!r} has invalid 'message'")

        raw_patterns = raw.get("patterns")
        compiled: list[re.Pattern[str]] = []
        if rule_type == "forbid_patterns":
            if not isinstance(raw_patterns, list) or not raw_patterns:
                raise ValueError(
                    f"policy rule {name!r} of type 'forbid_patterns' requires a non-empty "
                    "'patterns' list"
                )
            for pattern in raw_patterns:
                if not isinstance(pattern, str) or not pattern:
                    raise ValueError(f"policy rule {name!r} has invalid pattern {pattern!r}")
                try:
                    compiled.append(re.compile(pattern, re.I))
                except re.error as exc:
                    raise ValueError(
                        f"policy rule {name!r} has invalid regex {pattern!r}: {exc}"
                    ) from exc
        elif raw_patterns is not None:
            if not isinstance(raw_patterns, list) or raw_patterns:
                raise ValueError(
                    f"policy rule {name!r} of type {rule_type!r} must not define 'patterns'"
                )

        rules.append(
            PolicyRule(
                name=name,
                type=rule_type,
                message=raw_message,
                patterns=compiled,
            )
        )
    return rules


def load_rules(path: Path | str | None = None) -> list[PolicyRule]:
    text, label = _read_policy_text(path)
    try:
        data = yaml.load(text, Loader=_PolicyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid policy YAML ({label}): {exc}") from exc

    if not isinstance(data, Mapping):
        raise ValueError(f"policy YAML ({label}) must be a mapping where 'rules' must be a list")

    raw_rules = data.get("rules")
    if not isinstance(raw_rules, list):
        raise ValueError(f"policy YAML ({label}) 'rules' must be a list")
    _refuse_unknown_fields(data, ("rules",), f"policy YAML ({label})")
    return parse_rules(raw_rules, source=label)


class PolicyGuard:
    name = "policy"

    def __init__(self, rules: Sequence[PolicyRule]) -> None:
        self._rules = list(rules)

    @property
    def rules(self) -> tuple[PolicyRule, ...]:
        return tuple(self._rules)

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> PolicyGuard:
        return cls(load_rules(path))

    @classmethod
    def from_rules(cls, rules: Sequence[PolicyRule | Mapping[str, Any]]) -> PolicyGuard:
        return cls(parse_rules(rules))

    def check(self, request: Request, answer: Answer) -> HookResult:
        for rule in self._rules:
            if rule.type == "require_citation":
                if not _is_refusal(answer.text) and not answer.citations:
                    return HookResult.block(f"policy:{rule.name}", rule.message)
            elif rule.type == "forbid_patterns":
                if any(p.search(answer.text) for p in rule.patterns):
                    return HookResult.block(f"policy:{rule.name}", rule.message)
        return HookResult.allow()
