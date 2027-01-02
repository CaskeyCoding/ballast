from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

_PINNED_USES_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}")
_SECRETS_REF_RE = re.compile(r"\bsecrets\s*[.\[]", re.I)
_ENV_KEY_RE = re.compile(r"(API_KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.I)
_WITH_KEY_RE = re.compile(r"(token|password|secret|api_key)", re.I)
_WRITE_LINE_RE = re.compile(
    r"^\s*[A-Za-z0-9_-]+:\s*['\"]?(?:write|write-all)['\"]?\s*(?:#.*)?$",
    re.I | re.M,
)

_CHECKOUT_SHA = "3d3c42e5aac5ba805825da76410c181273ba90b1"
_SETUP_PYTHON_SHA = "6d4fd22b20465ccc0f7354476588e8df7c9ca0e0"
_CONTRIBUTOR_CMD = "python scripts/local_ci.py --contributor"
_PIP_PREFIX = "python -m pip install "
_HEAD_REF = "${{ github.event.pull_request.head.sha }}"


def _triggers_of(data: dict[Any, Any]) -> Any:
    return data["on"] if "on" in data else data.get(True)


def _workflow_violations(workflow_text: str, all_workflow_texts: Mapping[str, str]) -> list[str]:
    errors: list[str] = []

    seen_texts: set[str] = set()
    other_and_own = [*all_workflow_texts.values(), workflow_text]
    for text in other_and_own:
        if text in seen_texts:
            continue
        seen_texts.add(text)
        if "pull_request_target" in text.lower():
            errors.append("workflow text contains pull_request_target")
        try:
            other_data = yaml.safe_load(text)
        except Exception:
            errors.append("workflow YAML failed to parse")
            continue
        if isinstance(other_data, dict):
            trig = _triggers_of(other_data)
            if isinstance(trig, dict) and any(
                "pull_request_target" in str(key).lower() for key in trig
            ):
                errors.append("trigger keys contain pull_request_target")
            elif isinstance(trig, str) and "pull_request_target" in trig.lower():
                errors.append("trigger value contains pull_request_target")

    data = yaml.safe_load(workflow_text)
    if not isinstance(data, dict):
        errors.append("workflow root is not a mapping")
        return errors

    triggers = _triggers_of(data)
    if not isinstance(triggers, dict) or set(triggers.keys()) != {"pull_request"}:
        errors.append("triggers must be a mapping with only pull_request")
    else:
        pr_value = triggers.get("pull_request")
        if pr_value is not None and pr_value != {}:
            errors.append("pull_request trigger must not narrow event types or paths")

    low_text = workflow_text.lower()
    top_perms = data.get("permissions")
    if top_perms != {"contents": "read"} and top_perms != {}:
        errors.append("top-level permissions must be contents read")
    if isinstance(top_perms, dict) and any(str(v).lower() == "write" for v in top_perms.values()):
        errors.append("top-level permissions contain write")
    if _WRITE_LINE_RE.search(workflow_text):
        errors.append("workflow has a write permission line")

    conc = data.get("concurrency")
    if not isinstance(conc, dict):
        errors.append("concurrency must be a mapping")
    else:
        if conc.get("cancel-in-progress") is not True:
            errors.append("concurrency cancel-in-progress must be true")
        group = conc.get("group")
        if not isinstance(group, str) or not group or "github.event.pull_request" not in group:
            errors.append("concurrency group must reference github.event.pull_request")

    if _SECRETS_REF_RE.search(workflow_text):
        errors.append("workflow text references secrets")
    for bad_token in ("github_token", "api_key", "password", "id-token"):
        if bad_token in low_text:
            errors.append(f"workflow text contains forbidden token {bad_token}")

    top_env = data.get("env")
    if top_env is not None and top_env != {}:
        errors.append("top-level env must be empty or absent")

    jobs_raw = data.get("jobs")
    jobs_map: dict[Any, Any] = jobs_raw if isinstance(jobs_raw, dict) else {}
    if not isinstance(jobs_raw, dict) or not jobs_raw:
        errors.append("jobs must be a non-empty mapping")
    elif "contributor-checks" not in jobs_map:
        errors.append("jobs must include contributor-checks")

    all_steps: list[dict[str, Any]] = []
    total_steps = 0
    for job in jobs_map.values():
        if not isinstance(job, dict):
            errors.append("job entry must be a mapping")
            continue
        jperms = job.get("permissions")
        if jperms != {"contents": "read"}:
            errors.append("job permissions must be contents read")
        if isinstance(jperms, dict) and any(str(v).lower() == "write" for v in jperms.values()):
            errors.append("job permissions contain write")
        runs_on = job.get("runs-on")
        if not isinstance(runs_on, str) or not runs_on.startswith("ubuntu"):
            errors.append("job runs-on must be an ubuntu runner string")
        timeout = job.get("timeout-minutes")
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            errors.append("job timeout-minutes must be a positive integer")
        job_env = job.get("env")
        if job_env is not None and job_env != {}:
            errors.append("job env must be empty or absent")
        steps_raw = job.get("steps")
        if steps_raw is None:
            continue
        if not isinstance(steps_raw, list):
            errors.append("job steps must be a list")
            continue
        total_steps += len(steps_raw)
        for step in steps_raw:
            if isinstance(step, dict):
                all_steps.append(step)
            else:
                errors.append("step entry must be a mapping")

    checkout_steps: list[dict[str, Any]] = []
    setup_python_steps: list[dict[str, Any]] = []
    run_lines: list[str] = []

    for step in all_steps:
        step_env = step.get("env")
        if step_env is not None:
            if not isinstance(step_env, dict):
                errors.append("step env must be a mapping")
            else:
                for env_key, env_val in step_env.items():
                    if _ENV_KEY_RE.search(str(env_key)):
                        errors.append("step env key looks like a credential")
                    if "secrets." in str(env_val).lower():
                        errors.append("step env value references secrets")

        with_block = step.get("with")
        if with_block is not None:
            if not isinstance(with_block, dict):
                errors.append("step with must be a mapping")
            else:
                for w_key, w_val in with_block.items():
                    w_key_low = str(w_key).lower()
                    if w_key_low in ("cache", "cache-dependency-path"):
                        errors.append("with block must not configure caching")
                    if _WITH_KEY_RE.search(w_key_low):
                        errors.append("with key looks like a credential")
                    if "secrets." in str(w_val).lower():
                        errors.append("with value references secrets")

        uses_val = step.get("uses")
        uses_str = uses_val if isinstance(uses_val, str) else ""
        if uses_val is not None:
            if not isinstance(uses_val, str) or _PINNED_USES_RE.fullmatch(uses_str) is None:
                errors.append("uses must be pinned to a full 40 character lowercase hex sha")
            if "cache" in uses_str.split("@", 1)[0].lower():
                errors.append("cache actions are forbidden")

        if uses_str.startswith("actions/checkout@"):
            checkout_steps.append(step)
        if uses_str.startswith("actions/setup-python@"):
            setup_python_steps.append(step)

        run_val = step.get("run")
        if isinstance(run_val, str):
            for raw_line in run_val.splitlines():
                stripped = raw_line.strip()
                if stripped:
                    run_lines.append(stripped)

    if not checkout_steps:
        errors.append("workflow must have at least one checkout step")
    for step in checkout_steps:
        w_raw = step.get("with")
        w_map: dict[Any, Any] = w_raw if isinstance(w_raw, dict) else {}
        if not isinstance(w_raw, dict) or w_raw.get("persist-credentials") is not False:
            errors.append("checkout persist-credentials must be boolean false")
        fetch_depth = w_map.get("fetch-depth")
        if isinstance(fetch_depth, bool) or fetch_depth != 0:
            errors.append("checkout fetch-depth must be integer 0")
        if w_map.get("ref") != _HEAD_REF:
            errors.append("checkout ref must be the pull request head sha")

    if not setup_python_steps:
        errors.append("workflow must have at least one setup-python step")
    for step in setup_python_steps:
        w_raw = step.get("with")
        w_map = w_raw if isinstance(w_raw, dict) else {}
        if str(w_map.get("python-version")) != "3.11":
            errors.append("setup-python python-version must be 3.11")
        if "cache" in w_map:
            errors.append("setup-python must not set cache")

    if _CONTRIBUTOR_CMD not in run_lines:
        errors.append("run lines must include the exact contributor command")
    for line in run_lines:
        if line != _CONTRIBUTOR_CMD and not line.startswith(_PIP_PREFIX):
            errors.append("run lines may only run contributor local_ci or pip install")
        low_line = line.lower()
        for bad_cmd in (
            "ballast.eval",
            "eval_gate",
            "leak_scan",
            "secret_scan",
            "pytest",
            "mypy",
            "ruff ",
        ):
            if bad_cmd in low_line:
                errors.append(f"run line contains forbidden command token {bad_cmd}")

    pip_lines = [line for line in run_lines if line.startswith(_PIP_PREFIX)]
    if not any("-r requirements.lock" in line for line in pip_lines):
        errors.append("pip install lines must install -r requirements.lock")
    if not any("-e ." in line for line in pip_lines):
        errors.append("pip install lines must install -e .")

    if not 3 <= total_steps <= 5:
        errors.append("total step count across jobs must be between 3 and 5")

    return errors


def evaluate_workflow_rules(workflow_text: str, all_workflow_texts: Mapping[str, str]) -> list[str]:
    try:
        return _workflow_violations(workflow_text, all_workflow_texts)
    except Exception as exc:
        return [f"evaluation failed: {type(exc).__name__}: {exc}"]


def _contributing_violations(contributing_text: str) -> list[str]:
    errors: list[str] = []
    if "\u2014" in contributing_text:
        errors.append("contributing text contains an em dash")
    if "\u2013" in contributing_text:
        errors.append("contributing text contains an en dash")

    low = contributing_text.lower()
    for absent_phrase in (
        "no workflow runs on pull requests",
        "do not expect automatic",
        "github actions is not used",
    ):
        if absent_phrase in low:
            errors.append(f"forbidden phrase present: {absent_phrase}")

    for present_phrase in (
        "python scripts/local_ci.py --contributor",
        "automatically on every pull request",
        "first-time contributor",
        "approve workflow runs",
        "reads the whole diff",
        "no secrets",
        "no paid evaluation",
    ):
        if present_phrase not in low:
            errors.append(f"required phrase missing: {present_phrase}")

    lines = contributing_text.splitlines()
    section_start: int | None = None
    for idx, line in enumerate(lines):
        if line.strip() == "### Review and merge":
            section_start = idx
            break
    if section_start is None:
        errors.append("Review and merge section is missing")
        return errors

    item1_lines: list[str] = []
    in_item1 = False
    for line in lines[section_start + 1 :]:
        if line.startswith("## ") or line.startswith("### ") or line.startswith("2. "):
            break
        if line.startswith("1. "):
            in_item1 = True
        if in_item1:
            item1_lines.append(line)
    if not item1_lines:
        errors.append("Review and merge item 1 is missing")
    for line in item1_lines:
        if len(line) > 100:
            errors.append("Review and merge item 1 has a line longer than 100 characters")

    if "leak scan" not in contributing_text:
        errors.append("maintainer leak scan mention is missing")
    if "BALLAST_STRICT_LOCK" not in contributing_text:
        errors.append("BALLAST_STRICT_LOCK mention is missing")

    return errors


def evaluate_contributing_rules(contributing_text: str) -> list[str]:
    try:
        return _contributing_violations(contributing_text)
    except Exception as exc:
        return [f"evaluation failed: {type(exc).__name__}: {exc}"]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_workflows() -> tuple[str, dict[str, str]]:
    root = _repo_root()
    workflows_dir = root / ".github" / "workflows"
    paths = sorted(set(workflows_dir.glob("*.yml")) | set(workflows_dir.glob("*.yaml")))
    all_texts = {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8") for path in paths
    }
    wf_text = all_texts[".github/workflows/contributor-checks.yml"]
    return wf_text, all_texts


def _load_contributing() -> str:
    return (_repo_root() / "CONTRIBUTING.md").read_text(encoding="utf-8")


def _replace_once(text: str, old: str, new: str) -> str:
    assert old in text, f"target snippet not found: {old!r}"
    mutated = text.replace(old, new, 1)
    assert mutated != text
    return mutated


def _all_steps(workflow_text: str) -> list[dict[str, Any]]:
    data = yaml.safe_load(workflow_text)
    assert isinstance(data, dict)
    jobs = data["jobs"]
    assert isinstance(jobs, dict)
    steps: list[dict[str, Any]] = []
    for job in jobs.values():
        assert isinstance(job, dict)
        for step in job["steps"]:
            assert isinstance(step, dict)
            steps.append(step)
    return steps


def test_real_workflow_and_contributing_pass_rules() -> None:
    wf_text, all_texts = _load_workflows()
    assert len(all_texts) >= 2
    assert evaluate_workflow_rules(wf_text, all_texts) == []
    assert evaluate_contributing_rules(_load_contributing()) == []


def test_real_workflow_triggers_pull_request_only_both_key_forms() -> None:
    wf_text, _ = _load_workflows()
    data = yaml.safe_load(wf_text)
    assert isinstance(data, dict)
    assert True in data
    bool_triggers = data[True]
    assert isinstance(bool_triggers, dict)
    assert set(bool_triggers.keys()) == {"pull_request"}
    assert bool_triggers["pull_request"] in (None, {})

    quoted_text = _replace_once(wf_text, "\non:\n", "\n'on':\n")
    quoted_data = yaml.safe_load(quoted_text)
    assert isinstance(quoted_data, dict)
    assert "on" in quoted_data
    str_triggers = quoted_data["on"] if "on" in quoted_data else quoted_data.get(True)
    assert isinstance(str_triggers, dict)
    assert set(str_triggers.keys()) == {"pull_request"}
    assert evaluate_workflow_rules(quoted_text, {".github/workflows/cc.yml": quoted_text}) == []


def test_real_workflow_actions_pinned_to_expected_shas() -> None:
    wf_text, _ = _load_workflows()
    uses_values = [step["uses"] for step in _all_steps(wf_text) if "uses" in step]
    assert len(uses_values) == 2
    for uses in uses_values:
        assert isinstance(uses, str)
        assert _PINNED_USES_RE.fullmatch(uses) is not None
    checkout_uses = [u for u in uses_values if u.startswith("actions/checkout@")]
    setup_uses = [u for u in uses_values if u.startswith("actions/setup-python@")]
    assert checkout_uses == [f"actions/checkout@{_CHECKOUT_SHA}"]
    assert setup_uses == [f"actions/setup-python@{_SETUP_PYTHON_SHA}"]


def test_no_pull_request_target_in_any_workflow_file() -> None:
    workflows_dir = _repo_root() / ".github" / "workflows"
    paths = sorted(set(workflows_dir.glob("*.yml")) | set(workflows_dir.glob("*.yaml")))
    assert len(paths) >= 2
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "pull_request_target" not in text.lower()


def test_positive_minimal_variants_pass() -> None:
    wf_text, all_texts = _load_workflows()
    perms_empty = _replace_once(
        wf_text, "permissions:\n  contents: read\n\nconcurrency:", "permissions: {}\n\nconcurrency:"
    )
    assert evaluate_workflow_rules(perms_empty, all_texts) == []
    other_release = (
        "name: publish\non:\n  release:\n    types: [published]\n"
        "permissions:\n  id-token: write\njobs:\n  pub:\n    steps: []\n"
    )
    mixed = dict(all_texts)
    mixed[".github/workflows/release.yml"] = other_release
    assert evaluate_workflow_rules(wf_text, mixed) == []


def test_reject_pull_request_target_in_own_workflow() -> None:
    wf_text, all_texts = _load_workflows()
    trigger_mut = _replace_once(wf_text, "  pull_request:\n", "  pull_request_target:\n")
    assert evaluate_workflow_rules(trigger_mut, all_texts) != []
    raw_only_mut = wf_text + "\n# PULL_REQUEST_TARGET\n"
    assert evaluate_workflow_rules(raw_only_mut, all_texts) != []


def test_reject_pull_request_target_only_in_other_workflow() -> None:
    wf_text, all_texts = _load_workflows()
    poisoned = dict(all_texts)
    poisoned[".github/workflows/other.yml"] = (
        "name: other\non:\n  pull_request_target:\n    types: [opened]\njobs: {}\n"
    )
    violations = evaluate_workflow_rules(wf_text, poisoned)
    assert isinstance(violations, list) and violations != []


def test_reject_extra_trigger_push_and_filtered_pull_request() -> None:
    wf_text, all_texts = _load_workflows()
    push_mut = _replace_once(wf_text, "  pull_request:\n", "  pull_request:\n  push:\n")
    assert evaluate_workflow_rules(push_mut, all_texts) != []
    branch_mut = _replace_once(
        wf_text, "  pull_request:\n", "  pull_request:\n    branches: [main]\n"
    )
    assert evaluate_workflow_rules(branch_mut, all_texts) != []


def test_reject_top_level_write_permission() -> None:
    wf_text, all_texts = _load_workflows()
    write_mut = _replace_once(
        wf_text,
        "permissions:\n  contents: read\n\nconcurrency:",
        "permissions:\n  contents: write\n\nconcurrency:",
    )
    assert evaluate_workflow_rules(write_mut, all_texts) != []
    id_token_mut = _replace_once(
        wf_text,
        "permissions:\n  contents: read\n\nconcurrency:",
        "permissions:\n  contents: read\n  id-token: write\n\nconcurrency:",
    )
    assert evaluate_workflow_rules(id_token_mut, all_texts) != []


def test_reject_job_level_write_permission() -> None:
    wf_text, all_texts = _load_workflows()
    job_write = _replace_once(
        wf_text, "    permissions:\n      contents: read", "    permissions:\n      contents: write"
    )
    assert evaluate_workflow_rules(job_write, all_texts) != []
    job_perms_removed = _replace_once(wf_text, "    permissions:\n      contents: read\n", "")
    assert evaluate_workflow_rules(job_perms_removed, all_texts) != []


def test_reject_persist_credentials_true() -> None:
    wf_text, all_texts = _load_workflows()
    mut = _replace_once(wf_text, "persist-credentials: false", "persist-credentials: true")
    assert evaluate_workflow_rules(mut, all_texts) != []


def test_reject_fetch_depth_wrong_bool_or_missing() -> None:
    wf_text, all_texts = _load_workflows()
    wrong = _replace_once(wf_text, "fetch-depth: 0", "fetch-depth: 1")
    assert evaluate_workflow_rules(wrong, all_texts) != []
    as_bool = _replace_once(wf_text, "fetch-depth: 0", "fetch-depth: false")
    assert evaluate_workflow_rules(as_bool, all_texts) != []
    missing = _replace_once(wf_text, "          fetch-depth: 0\n", "")
    assert evaluate_workflow_rules(missing, all_texts) != []


def test_reject_checkout_ref_omitted_or_changed() -> None:
    wf_text, all_texts = _load_workflows()
    omitted = _replace_once(wf_text, f"          ref: {_HEAD_REF}\n", "")
    assert evaluate_workflow_rules(omitted, all_texts) != []
    changed = _replace_once(
        wf_text, f"          ref: {_HEAD_REF}\n", "          ref: ${{ github.ref }}\n"
    )
    assert evaluate_workflow_rules(changed, all_texts) != []


def test_reject_cache_on_setup_python_and_with_cache_keys() -> None:
    wf_text, all_texts = _load_workflows()
    cache_pip = _replace_once(
        wf_text,
        '          python-version: "3.11"\n',
        '          python-version: "3.11"\n          cache: pip\n',
    )
    assert evaluate_workflow_rules(cache_pip, all_texts) != []
    cache_dep = _replace_once(
        wf_text,
        "          fetch-depth: 0\n",
        "          fetch-depth: 0\n          cache-dependency-path: pyproject.toml\n",
    )
    assert evaluate_workflow_rules(cache_dep, all_texts) != []


def test_reject_actions_cache_step() -> None:
    wf_text, all_texts = _load_workflows()
    extra_step = (
        "        run: python scripts/local_ci.py --contributor\n\n"
        "      - name: Restore cache\n"
        f"        uses: actions/cache/restore@{'0' * 40}\n"
    )
    mut = _replace_once(
        wf_text,
        "        run: python scripts/local_ci.py --contributor\n",
        extra_step,
    )
    assert evaluate_workflow_rules(mut, all_texts) != []


def test_reject_tag_and_short_sha_and_uppercase_sha_pins() -> None:
    wf_text, all_texts = _load_workflows()
    tag_mut = _replace_once(wf_text, _CHECKOUT_SHA, "v4")
    assert evaluate_workflow_rules(tag_mut, all_texts) != []
    short_mut = _replace_once(wf_text, _SETUP_PYTHON_SHA, "abc1234")
    assert evaluate_workflow_rules(short_mut, all_texts) != []
    upper_mut = _replace_once(wf_text, _CHECKOUT_SHA, "A" * 40)
    assert evaluate_workflow_rules(upper_mut, all_texts) != []


def test_reject_secrets_references_in_env() -> None:
    wf_text, all_texts = _load_workflows()
    gh_token = _replace_once(
        wf_text,
        '          python-version: "3.11"\n',
        '          python-version: "3.11"\n        env:\n'
        "          GH_AUTH: ${{ secrets.GITHUB_TOKEN }}\n",
    )
    assert evaluate_workflow_rules(gh_token, all_texts) != []
    generic_secret = _replace_once(
        wf_text,
        '          python-version: "3.11"\n',
        '          python-version: "3.11"\n        env:\n'
        "          PLAIN_NAME: ${{ secrets.SOMETHING }}\n",
    )
    assert evaluate_workflow_rules(generic_secret, all_texts) != []


def test_reject_secret_like_env_and_with_keys() -> None:
    wf_text, all_texts = _load_workflows()
    env_key = _replace_once(
        wf_text,
        '          python-version: "3.11"\n',
        '          python-version: "3.11"\n        env:\n' "          API_TOKEN: literal-value\n",
    )
    assert evaluate_workflow_rules(env_key, all_texts) != []
    with_token = _replace_once(
        wf_text,
        "          fetch-depth: 0\n",
        "          fetch-depth: 0\n          token: literal-value\n",
    )
    assert evaluate_workflow_rules(with_token, all_texts) != []
    top_env = _replace_once(wf_text, "concurrency:\n", "env:\n  SOME_FLAG: '1'\n\nconcurrency:\n")
    assert evaluate_workflow_rules(top_env, all_texts) != []
    job_env = _replace_once(
        wf_text,
        "    timeout-minutes: 30\n",
        "    timeout-minutes: 30\n    env:\n      SOME_FLAG: '1'\n",
    )
    assert evaluate_workflow_rules(job_env, all_texts) != []


def test_reject_timeout_removed_zero_or_bool() -> None:
    wf_text, all_texts = _load_workflows()
    removed = _replace_once(wf_text, "    timeout-minutes: 30\n", "")
    assert evaluate_workflow_rules(removed, all_texts) != []
    zero = _replace_once(wf_text, "timeout-minutes: 30", "timeout-minutes: 0")
    assert evaluate_workflow_rules(zero, all_texts) != []
    as_bool = _replace_once(wf_text, "timeout-minutes: 30", "timeout-minutes: true")
    assert evaluate_workflow_rules(as_bool, all_texts) != []


def test_reject_cancel_in_progress_false_and_missing_concurrency() -> None:
    wf_text, all_texts = _load_workflows()
    cancel_false = _replace_once(wf_text, "cancel-in-progress: true", "cancel-in-progress: false")
    assert evaluate_workflow_rules(cancel_false, all_texts) != []
    no_conc = _replace_once(
        wf_text,
        "concurrency:\n  group: contributor-checks-${{ github.event.pull_request.number }}\n"
        "  cancel-in-progress: true\n\n",
        "",
    )
    assert evaluate_workflow_rules(no_conc, all_texts) != []
    bad_group = _replace_once(
        wf_text,
        "group: contributor-checks-${{ github.event.pull_request.number }}",
        "group: contributor-checks-static",
    )
    assert evaluate_workflow_rules(bad_group, all_texts) != []


def test_reject_non_ubuntu_runs_on() -> None:
    wf_text, all_texts = _load_workflows()
    mut = _replace_once(wf_text, "runs-on: ubuntu-latest", "runs-on: windows-latest")
    assert evaluate_workflow_rules(mut, all_texts) != []
    list_mut = _replace_once(wf_text, "runs-on: ubuntu-latest", "runs-on: [self-hosted, linux]")
    assert evaluate_workflow_rules(list_mut, all_texts) != []


def test_reject_python_version_312() -> None:
    wf_text, all_texts = _load_workflows()
    mut = _replace_once(wf_text, 'python-version: "3.11"', 'python-version: "3.12"')
    assert evaluate_workflow_rules(mut, all_texts) != []


def test_reject_local_ci_default_mode_without_contributor_flag() -> None:
    wf_text, all_texts = _load_workflows()
    mut = _replace_once(wf_text, f"run: {_CONTRIBUTOR_CMD}", "run: python scripts/local_ci.py")
    assert evaluate_workflow_rules(mut, all_texts) != []


def test_reject_extra_eval_gate_pytest_or_make_eval_run_lines() -> None:
    wf_text, all_texts = _load_workflows()
    anchor = "          python -m pip install -r requirements.lock\n"
    for extra_cmd in (
        "python -m ballast.eval.gate",
        "python -m pytest",
        "make eval",
        "python -m pip install pytest",
        "python -m pip install mypy",
    ):
        mut = _replace_once(wf_text, anchor, f"{anchor}          {extra_cmd}\n")
        assert evaluate_workflow_rules(mut, all_texts) != [], extra_cmd


def test_reject_missing_requirements_lock_or_editable_install() -> None:
    wf_text, all_texts = _load_workflows()
    no_lock = _replace_once(wf_text, "          python -m pip install -r requirements.lock\n", "")
    assert evaluate_workflow_rules(no_lock, all_texts) != []
    no_editable = _replace_once(
        wf_text, "          python -m pip install --no-deps --no-build-isolation -e .\n", ""
    )
    assert evaluate_workflow_rules(no_editable, all_texts) != []
    no_contributor_cmd = _replace_once(
        wf_text,
        f"        run: {_CONTRIBUTOR_CMD}\n",
        "        run: |\n" "          python -m pip install -e .\n",
    )
    assert evaluate_workflow_rules(no_contributor_cmd, all_texts) != []


def test_reject_job_key_and_step_count_and_malformed_structures() -> None:
    wf_text, all_texts = _load_workflows()
    renamed_job = _replace_once(wf_text, "  contributor-checks:\n", "  checks-renamed:\n")
    assert evaluate_workflow_rules(renamed_job, all_texts) != []
    too_few = _replace_once(
        wf_text,
        "      - name: Run contributor checks\n"
        "        run: python scripts/local_ci.py --contributor\n",
        "",
    )
    assert evaluate_workflow_rules(too_few, all_texts) != []
    for malformed in ("jobs: [\n", "- just\n- a\n- list\n"):
        result = evaluate_workflow_rules(malformed, all_texts)
        assert isinstance(result, list) and result != []
    weird_shapes: list[dict[str, Any]] = [
        {"jobs": "not-a-dict"},
        {"jobs": {"contributor-checks": "not-a-dict"}},
        {"jobs": {"contributor-checks": {"steps": "not-a-list"}}},
    ]
    base = yaml.safe_load(wf_text)
    assert isinstance(base, dict)
    for patch in weird_shapes:
        doc: dict[Any, Any] = dict(base)
        doc.update(patch)
        text = yaml.safe_dump(doc)
        result = evaluate_workflow_rules(text, all_texts)
        assert isinstance(result, list) and result != []


def test_contributing_rejects_em_and_en_dashes() -> None:
    text = _load_contributing()
    with_em = _replace_once(text, "1. A read-only, secretless", "1. A read-only\u2014secretless")
    assert evaluate_contributing_rules(with_em) != []
    with_en = _replace_once(text, "1. A read-only, secretless", "1. A read-only\u2013secretless")
    assert evaluate_contributing_rules(with_en) != []


def test_contributing_rejects_false_no_workflow_phrases() -> None:
    text = _load_contributing()
    anchor = "1. A read-only, secretless GitHub Actions workflow runs"
    assert anchor in text
    for phrase in (
        "No workflow runs on pull requests.",
        "Do not expect automatic checks.",
        "GitHub Actions is not used here.",
    ):
        mut = _replace_once(text, anchor, f"{anchor} {phrase}")
        assert evaluate_contributing_rules(mut) != [], phrase


def test_contributing_rejects_missing_first_time_approval_sentence() -> None:
    text = _load_contributing()
    old = (
        "   First-time contributors may have to wait for a maintainer"
        " to approve workflow runs before those\n"
        "   checks start on their pull request."
    )
    assert old in text
    mut = _replace_once(text, old, "   Checks start right away.")
    assert evaluate_contributing_rules(mut) != []
    no_approve = _replace_once(text, "approve workflow runs", "start workflow runs")
    assert evaluate_contributing_rules(no_approve) != []
    no_first_time = _replace_once(text, "First-time contributors", "Contributors")
    assert evaluate_contributing_rules(no_first_time) != []


def test_contributing_requires_each_required_phrase() -> None:
    text = _load_contributing()
    required = (
        "python scripts/local_ci.py --contributor",
        "automatically on every pull request",
        "first-time contributor",
        "approve workflow runs",
        "reads the whole diff",
        "no secrets",
        "no paid evaluation",
    )
    for phrase in required:
        assert phrase in text.lower(), phrase
        mut = re.sub(re.escape(phrase), "REPLACED", text, flags=re.I)
        assert mut != text
        assert phrase not in mut.lower()
        assert evaluate_contributing_rules(mut) != [], phrase


def test_contributing_item1_line_length_and_maintainer_checks() -> None:
    text = _load_contributing()
    long_line = _replace_once(
        text, "1. A read-only, secretless", "1. " + ("word " * 25) + "secretless"
    )
    first_line = next(
        line for line in long_line.splitlines() if line.startswith("1. ") and "secretless" in line
    )
    assert len(first_line) > 100
    assert evaluate_contributing_rules(long_line) != []

    no_leak_scan = text.replace("leak scan", "private audit")
    assert no_leak_scan != text and "leak scan" not in no_leak_scan
    assert evaluate_contributing_rules(no_leak_scan) != []

    no_strict_lock = text.replace("BALLAST_STRICT_LOCK", "STRICT_LOCK_DISABLED")
    assert no_strict_lock != text and "BALLAST_STRICT_LOCK" not in no_strict_lock
    assert evaluate_contributing_rules(no_strict_lock) != []

    real_item1 = []
    in_item1 = False
    section_found = False
    for line in text.splitlines():
        if line.strip() == "### Review and merge":
            section_found = True
            continue
        if not section_found:
            continue
        if line.startswith("2. ") or (line.startswith("### ") and in_item1):
            break
        if line.startswith("1. ") and not in_item1:
            in_item1 = True
        if in_item1:
            real_item1.append(line)
    assert real_item1 and all(len(line) <= 100 for line in real_item1)


def test_contributing_missing_review_section_returns_violations() -> None:
    text = _load_contributing()
    mut = _replace_once(text, "### Review and merge", "### Merging notes")
    result = evaluate_contributing_rules(mut)
    assert isinstance(result, list) and result != []
