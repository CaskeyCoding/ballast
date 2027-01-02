from __future__ import annotations

import copy
import re
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, cast

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

_CHECK_CMD = "python scripts/local_ci.py --contributor"
_INSTALL_LINES = [
    "python -m pip install -r requirements.lock",
    "python -m pip install --no-deps --no-build-isolation -e .",
]
_EXPECTED_GROUP = "contributor-checks-${{ github.event.pull_request.number }}"
_ALLOWED_RUNNERS = {"ubuntu-latest", "ubuntu-22.04", "ubuntu-24.04", "ubuntu-26.04"}
ALLOWED_OTHER_WORKFLOW_TRIGGERS: frozenset[str] = frozenset(
    {"push", "release", "schedule", "workflow_dispatch"}
)
UNKNOWN_TRIGGER_VALUE = "unknown_trigger_probe_xyz"
_PIN_RE = re.compile(r"[^@\s]+@[0-9a-f]{40}")
_PY_VERSION_RE = re.compile(r"\d+\.\d+(\.\d+)?")
_SECRETS_RE = re.compile(r"\bsecrets\s*[.\[]", re.I)
_FORBIDDEN_KEY_CODES = {
    "env": "forbidden-key-env",
    "environment": "forbidden-key-environment",
    "if": "forbidden-key-if",
    "continue-on-error": "forbidden-key-continue-on-error",
}

_ALLOWED_ACTION_REPOS = ("actions/checkout", "actions/setup-python")
_ALLOWED_TOP_KEYS: frozenset[Any] = frozenset(
    {"name", "on", True, "permissions", "concurrency", "jobs"}
)
_ALLOWED_JOB_KEYS: frozenset[str] = frozenset(
    {"name", "runs-on", "timeout-minutes", "permissions", "steps"}
)
_ALLOWED_STEP_KEYS: frozenset[str] = frozenset({"name", "uses", "with", "run"})
_CHECKOUT_WITH_KEYS: frozenset[str] = frozenset({"persist-credentials", "fetch-depth"})
_SETUP_WITH_KEYS: frozenset[str] = frozenset({"python-version"})

Mutator = Callable[[dict[str, Any]], None]
ApplyFn = Callable[[dict[str, Any], str], tuple[dict[str, Any], str]]
WorkflowFiles = dict[str, tuple[dict[str, Any], str]]
FilesApplyFn = Callable[[WorkflowFiles], WorkflowFiles]


def _on_block(workflow: Mapping[Any, Any]) -> Any:
    if "on" in workflow:
        return workflow["on"]
    if True in workflow:
        return workflow[True]
    if "true" in workflow:
        return workflow["true"]
    return None


def _iter_jobs(workflow: Mapping[Any, Any]) -> list[dict[str, Any]]:
    if not isinstance(workflow, Mapping):
        return []
    jobs = workflow.get("jobs")
    if not isinstance(jobs, dict):
        return []
    out: list[dict[str, Any]] = []
    for value in jobs.values():
        if isinstance(value, dict):
            out.append(cast("dict[str, Any]", value))
    return out


def _iter_steps(workflow: Mapping[Any, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for job in _iter_jobs(workflow):
        raw_steps = job.get("steps")
        if isinstance(raw_steps, list):
            for item in raw_steps:
                if isinstance(item, dict):
                    steps.append(cast("dict[str, Any]", item))
    return steps


def _collect_keys(node: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str):
                found.add(key)
            found.update(_collect_keys(value))
    elif isinstance(node, list):
        for item in node:
            found.update(_collect_keys(item))
    return found


def _contains_write_value(node: Any) -> bool:
    if isinstance(node, dict):
        for value in node.values():
            if isinstance(value, str) and value.lower() == "write":
                return True
            if _contains_write_value(value):
                return True
        return False
    if isinstance(node, list):
        return any(_contains_write_value(item) for item in node)
    return False


def _iter_permissions_values(node: Any) -> list[Any]:
    found: list[Any] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "permissions":
                found.append(value)
            found.extend(_iter_permissions_values(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_iter_permissions_values(item))
    return found


def _action_name(step: Mapping[str, Any]) -> str:
    uses = step.get("uses")
    return uses.split("@", 1)[0] if isinstance(uses, str) else ""


def _is_checkout_step(step: Mapping[str, Any]) -> bool:
    return _action_name(step) == "actions/checkout"


def _is_setup_python_step(step: Mapping[str, Any]) -> bool:
    return _action_name(step) == "actions/setup-python"


def _run_command_rules(steps: list[dict[str, Any]], codes: set[str]) -> None:
    install_steps: list[dict[str, Any]] = []
    other_run_steps: list[dict[str, Any]] = []
    for step in steps:
        run_val = step.get("run")
        if isinstance(run_val, str):
            if "${" in run_val:
                codes.add("run-contains-expression")
            if "pip install" in run_val:
                install_steps.append(step)
            else:
                other_run_steps.append(step)
        if "uses" not in step and "run" not in step:
            codes.add("unexpected-step-or-command")

    if len(install_steps) != 1:
        codes.add("install-lines-mismatch")
    else:
        run_text = install_steps[0].get("run")
        lines = (
            [ln.strip() for ln in run_text.splitlines() if ln.strip()]
            if isinstance(run_text, str)
            else []
        )
        if lines != _INSTALL_LINES:
            codes.add("install-lines-mismatch")

    if len(other_run_steps) != 1:
        codes.add("unexpected-step-or-command")
        codes.add("check-command-mismatch")
    else:
        only_run = other_run_steps[0].get("run")
        if not isinstance(only_run, str) or only_run.strip() != _CHECK_CMD:
            codes.add("check-command-mismatch")


def _trigger_names(workflow: Mapping[Any, Any]) -> set[str]:
    tr = _on_block(workflow)
    if isinstance(tr, dict):
        return {str(k) for k in tr.keys() if not isinstance(k, bool)}
    if isinstance(tr, list):
        return {str(x) for x in tr if isinstance(x, str)}
    if isinstance(tr, str):
        return {tr}
    return set()


def check_workflow_rules(workflow: Mapping[str, Any], raw_text: str) -> list[str]:
    try:
        if not isinstance(workflow, Mapping) or not isinstance(raw_text, str):
            return ["workflow-structure-invalid"]
        codes: set[str] = set()
        low_raw = raw_text.lower()
        wf_any = cast("Mapping[Any, Any]", workflow)
        triggers = _on_block(wf_any)
        trig_names = _trigger_names(wf_any)

        if "pull_request_target" in low_raw or "pull_request_target" in trig_names:
            codes.add("pull-request-target-present")

        if (
            not isinstance(triggers, dict)
            or set(triggers.keys()) != {"pull_request"}
            or triggers.get("pull_request") not in (None, {})
        ):
            codes.add("trigger-not-pull-request-only")

        top_keys: set[Any] = set(wf_any.keys())
        for tk in sorted(top_keys - _ALLOWED_TOP_KEYS, key=str):
            codes.add(f"top-key-not-allowed:{tk}")
        if "defaults" in _collect_keys(wf_any):
            codes.add("defaults-key-present")

        jobs_map_raw = wf_any.get("jobs")
        if not isinstance(jobs_map_raw, dict) or set(jobs_map_raw.keys()) != {"contributor-checks"}:
            codes.add("job-set-not-exact")
        if isinstance(jobs_map_raw, dict):
            for extra_job in sorted(set(jobs_map_raw.keys()) - {"contributor-checks"}, key=str):
                codes.add(f"job-name-not-allowed:{extra_job}")

        jobs = _iter_jobs(wf_any)
        steps = _iter_steps(wf_any)

        perms_bad = workflow.get("permissions") != {"contents": "read"} or any(
            job.get("permissions") != {"contents": "read"} for job in jobs
        )
        if perms_bad or any(_contains_write_value(p) for p in _iter_permissions_values(workflow)):
            codes.add("permissions-not-read-only")

        for job in jobs:
            jkeys = set(job.keys())
            for k in sorted(jkeys - _ALLOWED_JOB_KEYS, key=str):
                codes.add(f"job-key-not-allowed:{k}")
            for mk in sorted(_ALLOWED_JOB_KEYS - jkeys, key=str):
                codes.add(f"job-key-missing:{mk}")

        checkout_steps = [s for s in steps if _is_checkout_step(s)]
        setup_steps = [s for s in steps if _is_setup_python_step(s)]
        if not checkout_steps:
            codes.add("checkout-not-present")
        for step in checkout_steps:
            w_raw = step.get("with")
            w = w_raw if isinstance(w_raw, dict) else {}
            if not isinstance(w_raw, dict) or "persist-credentials" not in w:
                codes.add("persist-credentials-not-false")
            elif w.get("persist-credentials") is not False:
                codes.add("persist-credentials-not-false")
            depth = w.get("fetch-depth")
            if not (type(depth) is int and depth == 0):
                codes.add("fetch-depth-not-zero")
            if isinstance(w_raw, dict) and "ref" in w_raw:
                codes.add("checkout-ref-overridden")
            if isinstance(w_raw, dict):
                for wk in sorted(set(w_raw.keys()) - _CHECKOUT_WITH_KEYS, key=str):
                    codes.add(f"with-key-not-allowed:{wk}")

        for step in steps:
            action = _action_name(step).lower()
            w_raw = step.get("with")
            has_cache_with = isinstance(w_raw, dict) and (
                "cache" in w_raw or "cache-dependency-path" in w_raw
            )
            if "cache" in action or has_cache_with:
                codes.add("cache-present")
            if "uses" in step:
                uses = step.get("uses")
                uses_s = uses.strip() if isinstance(uses, str) else ""
                if not uses_s or _PIN_RE.fullmatch(uses_s) is None:
                    codes.add("action-not-full-sha")
                action_repo = uses_s.split("@", 1)[0] if uses_s else ""
                if action_repo not in _ALLOWED_ACTION_REPOS:
                    codes.add("action-not-allowed")
                    codes.add(f"action-not-allowed:{action_repo}")
            skeys = set(step.keys())
            for sk in sorted(skeys - _ALLOWED_STEP_KEYS, key=str):
                codes.add(f"step-key-not-allowed:{sk}")
            if isinstance(w_raw, dict):
                for wval in w_raw.values():
                    if isinstance(wval, str):
                        if "${{" in wval:
                            codes.add("expression-in-run-or-with")
                        if "github.token" in wval.lower():
                            codes.add("github-token-reference")
            run_val = step.get("run")
            if isinstance(run_val, str) and "${{" in run_val:
                codes.add("expression-in-run-or-with")

        if not setup_steps:
            codes.add("setup-python-not-present")
        for step in setup_steps:
            w_raw = step.get("with")
            ver = w_raw.get("python-version") if isinstance(w_raw, dict) else None
            if not (isinstance(ver, str) and _PY_VERSION_RE.fullmatch(ver)):
                codes.add("python-version-invalid")
            if isinstance(w_raw, dict):
                for wk in sorted(set(w_raw.keys()) - _SETUP_WITH_KEYS, key=str):
                    codes.add(f"with-key-not-allowed:{wk}")

        if len(steps) != 4 or len(checkout_steps) != 1 or len(setup_steps) != 1:
            codes.add("step-roles-not-exact")

        if not jobs:
            codes.add("timeout-out-of-bounds")
            codes.add("non-standard-ubuntu-runner")
        for job in jobs:
            t = job.get("timeout-minutes")
            if not (type(t) is int and 1 <= t <= 30):
                codes.add("timeout-out-of-bounds")
            r = job.get("runs-on")
            if not (isinstance(r, str) and r in _ALLOWED_RUNNERS):
                codes.add("non-standard-ubuntu-runner")

        concurrency = workflow.get("concurrency")
        if not isinstance(concurrency, dict) or concurrency.get("group") != _EXPECTED_GROUP:
            codes.add("concurrency-group-mismatch")
        if not isinstance(concurrency, dict) or concurrency.get("cancel-in-progress") is not True:
            codes.add("cancel-in-progress-not-true")

        all_keys = _collect_keys(workflow)
        for bad_key, code in _FORBIDDEN_KEY_CODES.items():
            if bad_key in all_keys:
                codes.add(code)

        for step in steps:
            w_raw = step.get("with")
            if isinstance(w_raw, dict) and ("token" in w_raw or "password" in w_raw):
                codes.add("secrets-reference")
        if "secrets" in low_raw or _SECRETS_RE.search(raw_text) or "github_token" in low_raw:
            codes.add("secrets-reference")
        if "github.token" in low_raw:
            codes.add("github-token-reference")

        _run_command_rules(steps, codes)
        return sorted(codes)
    except Exception:
        return ["workflow-structure-invalid"]


def check_all_workflows_rules(
    files: Mapping[str, tuple[Mapping[str, Any], str]],
) -> list[str]:
    try:
        if not isinstance(files, Mapping):
            return ["workflows-structure-invalid"]
        codes: set[str] = set()
        basenames: set[str] = set()
        for fname in files.keys():
            basenames.add(PurePosixPath(str(fname).replace("\\", "/")).name)
        if "contributor-checks.yml" not in basenames:
            codes.add("contributor-workflow-missing")

        for fname in sorted(files.keys(), key=str):
            pair = files[fname]
            wf, raw = pair
            if not isinstance(wf, Mapping) or not isinstance(raw, str):
                codes.add("workflows-structure-invalid")
                continue
            base = PurePosixPath(str(fname).replace("\\", "/")).name
            if PurePosixPath(base).suffix.lower() not in (".yml", ".yaml"):
                continue
            is_contrib = base == "contributor-checks.yml"
            trig_names = _trigger_names(cast("Mapping[Any, Any]", wf))
            low_raw = raw.lower()
            if "pull_request_target" in low_raw or "pull_request_target" in trig_names:
                codes.add("pull-request-target-present")
            if not is_contrib:
                if "pull_request" in trig_names:
                    codes.add("pull-request-outside-contributor")
                if "workflow_run" in trig_names:
                    codes.add("workflow-run-outside-contributor")
                for trig in sorted(trig_names):
                    if trig not in ALLOWED_OTHER_WORKFLOW_TRIGGERS:
                        codes.add(f"other-file-trigger-not-allowed:{trig}")
                if not trig_names:
                    codes.add("other-file-trigger-not-allowed:<empty>")
            if is_contrib:
                codes.update(check_workflow_rules(wf, raw))
            elif base == "publish-pypi.yml":
                codes.update(check_publish_workflow_rules(wf, raw))
        return sorted(codes)
    except Exception:
        return ["workflows-structure-invalid"]


def check_publish_workflow_rules(workflow: Mapping[str, Any], raw_text: str) -> list[str]:
    try:
        if not isinstance(workflow, Mapping) or not isinstance(raw_text, str):
            return ["publish-workflow-structure-invalid"]
        codes: set[str] = set()
        triggers = _on_block(workflow)
        trigger_keys = set(triggers.keys()) if isinstance(triggers, dict) else set()
        if not isinstance(triggers, dict) or trigger_keys != {"release", "workflow_dispatch"}:
            codes.add("publish-unexpected-trigger")
        if isinstance(triggers, dict) and "workflow_run" in triggers:
            codes.add("publish-workflow-run-present")
        if "pull_request_target" in raw_text.lower() or "pull_request" in trigger_keys:
            codes.add("publish-unexpected-trigger")
        return sorted(codes)
    except Exception:
        return ["publish-workflow-structure-invalid"]


def check_contributing_rules(text: str) -> list[str]:
    try:
        if not isinstance(text, str):
            return ["contributing-structure-invalid"]
        codes: set[str] = set()
        low = text.lower()
        if "\u2014" in text or "\u2013" in text:
            codes.add("contributing-em-or-en-dash")
        if "no workflow runs on pull requests" in low or "do not expect automatic" in low:
            codes.add("contributing-stale-no-workflow-claim")
        if "github actions is not used" in low:
            codes.add("contributing-stale-actions-not-used")
        if _CHECK_CMD not in text:
            codes.add("contributing-missing-command")
        if not ("merge conflict" in low and "not run" in low):
            codes.add("contributing-missing-merge-conflict-note")
        if not ("outside contributors" in low and "approv" in low):
            codes.add("contributing-missing-outside-approval")
        if not (
            "reads the whole diff" in low and "leak scan" in low and "BALLAST_STRICT_LOCK" in text
        ):
            codes.add("contributing-missing-maintainer-review")
        return sorted(codes)
    except Exception:
        return ["contributing-structure-invalid"]


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"expected one match for snippet, got {text.count(old)}"
    return text.replace(old, new, 1)


def _triggers_mut(workflow: dict[str, Any]) -> dict[str, Any]:
    trigs = _on_block(workflow)
    assert isinstance(trigs, dict)
    return cast("dict[str, Any]", trigs)


def _first_job(workflow: dict[str, Any]) -> dict[str, Any]:
    jobs = _iter_jobs(workflow)
    assert jobs
    return jobs[0]


def _steps_list(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    raw_steps = _first_job(workflow).get("steps")
    assert isinstance(raw_steps, list)
    return cast("list[dict[str, Any]]", raw_steps)


def _find_step(workflow: dict[str, Any], needle: str) -> dict[str, Any]:
    for step in _iter_steps(workflow):
        uses = step.get("uses")
        if isinstance(uses, str) and uses.startswith(needle):
            return step
        run = step.get("run")
        if isinstance(run, str) and needle in run:
            return step
    raise AssertionError("target step not found in workflow")


def _with_mut(step: dict[str, Any]) -> dict[str, Any]:
    w = step.get("with")
    assert isinstance(w, dict)
    return cast("dict[str, Any]", w)


def _checkout_step(workflow: dict[str, Any]) -> dict[str, Any]:
    return _find_step(workflow, "actions/checkout@")


def _checkout_with(workflow: dict[str, Any]) -> dict[str, Any]:
    return _with_mut(_checkout_step(workflow))


def _setup_step(workflow: dict[str, Any]) -> dict[str, Any]:
    return _find_step(workflow, "actions/setup-python@")


def _setup_with(workflow: dict[str, Any]) -> dict[str, Any]:
    return _with_mut(_setup_step(workflow))


def _check_step(workflow: dict[str, Any]) -> dict[str, Any]:
    return _find_step(workflow, _CHECK_CMD)


def _mutate_dict(fn: Mutator) -> ApplyFn:
    def apply(base_workflow: dict[str, Any], base_raw: str) -> tuple[dict[str, Any], str]:
        mut = copy.deepcopy(base_workflow)
        fn(mut)
        out_raw = yaml.safe_dump(mut, sort_keys=False)
        loaded = yaml.safe_load(out_raw)
        assert isinstance(loaded, dict)
        return cast("dict[str, Any]", loaded), out_raw

    return apply


def _mutate_raw(fn: Callable[[str], str]) -> ApplyFn:
    def apply(base_workflow: dict[str, Any], base_raw: str) -> tuple[dict[str, Any], str]:
        out_raw = fn(base_raw)
        assert out_raw != base_raw
        loaded = yaml.safe_load(out_raw)
        assert isinstance(loaded, dict)
        return cast("dict[str, Any]", loaded), out_raw

    return apply


def _set_checkout_ref(wf: dict[str, Any]) -> None:
    _checkout_with(wf)["ref"] = "${{ github.event.pull_request.head.sha }}"


def _set_token_secret(wf: dict[str, Any]) -> None:
    _checkout_with(wf)["token"] = "${{ secrets.GITHUB_TOKEN }}"


def _set_publish_workflow_run(wf: dict[str, Any]) -> None:
    _triggers_mut(wf)["workflow_run"] = {"types": ["completed"]}


def _set_contributor_workflow_run(wf: dict[str, Any]) -> None:
    _triggers_mut(wf)["workflow_run"] = {"types": ["completed"]}


def _sub_dict(workflow: dict[str, Any], key: str) -> dict[str, Any]:
    value = workflow.get(key)
    assert isinstance(value, dict)
    return cast("dict[str, Any]", value)


def _add_top_issues_write(wf: dict[str, Any]) -> None:
    _sub_dict(wf, "permissions").update({"issues": "write"})


def _set_pr_title_run(wf: dict[str, Any]) -> None:
    _check_step(wf).update(
        {
            "run": (
                "echo ${{ github.event.pull_request.title }} && "
                "python scripts/local_ci.py --contributor"
            )
        }
    )


def _update_both_shas(wf: dict[str, Any]) -> None:
    _checkout_step(wf).update({"uses": "actions/checkout@" + "c" * 40})
    _setup_step(wf).update({"uses": "actions/setup-python@" + "d" * 40})


def _update_py312_and_name(wf: dict[str, Any]) -> None:
    setup = _setup_step(wf)
    _with_mut(setup).update({"python-version": "3.12"})
    setup.update({"name": "Set up Python 3.12"})


_BASE_FAULT_CASES: list[dict[str, Any]] = [
    {
        "faultName": "pull_request_target_trigger",
        "violationCode": "pull-request-target-present",
        "target": "contributor",
        "apply": _mutate_raw(
            lambda raw: _replace_once(
                raw, "on:\n  pull_request:\n", "on:\n  pull_request_target:\n"
            )
        ),
    },
    {
        "faultName": "id_token_write_on_job",
        "violationCode": "permissions-not-read-only",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _first_job(wf).update(
                {"permissions": {"contents": "read", "id-token": "write"}}
            )
        ),
    },
    {
        "faultName": "top_write_permission_added",
        "violationCode": "permissions-not-read-only",
        "target": "contributor",
        "apply": _mutate_dict(_add_top_issues_write),
    },
    {
        "faultName": "persist_credentials_true",
        "violationCode": "persist-credentials-not-false",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _checkout_with(wf).update({"persist-credentials": True})),
    },
    {
        "faultName": "persist_credentials_removed",
        "violationCode": "persist-credentials-not-false",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _checkout_with(wf).pop("persist-credentials", None)),
    },
    {
        "faultName": "fetch_depth_removed",
        "violationCode": "fetch-depth-not-zero",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _checkout_with(wf).pop("fetch-depth", None)),
    },
    {
        "faultName": "pip_cache_input_on_setup_python",
        "violationCode": "cache-present",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _setup_with(wf).update({"cache": "pip"})),
    },
    {
        "faultName": "actions_cache_step_with_full_sha",
        "violationCode": "cache-present",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _steps_list(wf).insert(
                1,
                {
                    "name": "Cache packages",
                    "uses": "actions/cache@" + "a" * 40,
                    "with": {"path": "some-cache"},
                },
            )
        ),
    },
    {
        "faultName": "pr_title_expression_in_run_command",
        "violationCode": "run-contains-expression",
        "target": "contributor",
        "apply": _mutate_dict(_set_pr_title_run),
    },
    {
        "faultName": "pr_title_expression_separate_step",
        "violationCode": "run-contains-expression",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _steps_list(wf).insert(
                2,
                {
                    "name": "Echo title",
                    "run": "echo ${{ github.event.pull_request.title }}",
                },
            )
        ),
    },
    {
        "faultName": "title_appended_after_pip_install_chain",
        "violationCode": "install-lines-mismatch",
        "target": "contributor",
        "apply": _mutate_raw(
            lambda raw: _replace_once(
                raw,
                "python -m pip install -r requirements.lock\n",
                "python -m pip install -r requirements.lock && echo pull-request-title\n",
            )
        ),
    },
    {
        "faultName": "single_group_for_all_prs",
        "violationCode": "concurrency-group-mismatch",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _sub_dict(wf, "concurrency").update({"group": "contributor-checks"})
        ),
    },
    {
        "faultName": "cancel_in_progress_false_value",
        "violationCode": "cancel-in-progress-not-true",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _sub_dict(wf, "concurrency").update({"cancel-in-progress": False})
        ),
    },
    {
        "faultName": "continue_on_error_on_check_step",
        "violationCode": "forbidden-key-continue-on-error",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _check_step(wf).update({"continue-on-error": True})),
    },
    {
        "faultName": "continue_on_error_on_job",
        "violationCode": "forbidden-key-continue-on-error",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"continue-on-error": True})),
    },
    {
        "faultName": "job_if_false_skips_check",
        "violationCode": "forbidden-key-if",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"if": "false"})),
    },
    {
        "faultName": "step_if_false_on_check_step",
        "violationCode": "forbidden-key-if",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _check_step(wf).update({"if": "false"})),
    },
    {
        "faultName": "job_uses_pypi_environment",
        "violationCode": "forbidden-key-environment",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"environment": "pypi"})),
    },
    {
        "faultName": "step_level_environment_key",
        "violationCode": "forbidden-key-environment",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _check_step(wf).update({"environment": "pypi"})),
    },
    {
        "faultName": "root_level_environment_key",
        "violationCode": "forbidden-key-environment",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: wf.update({"environment": "pypi"})),
    },
    {
        "faultName": "job_env_key_added",
        "violationCode": "forbidden-key-env",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _first_job(wf).update({"env": {"DUMMY_SETTING": "value"}})
        ),
    },
    {
        "faultName": "larger_paid_runner_label",
        "violationCode": "non-standard-ubuntu-runner",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _first_job(wf).update({"runs-on": "ubuntu-latest-16-cores"})
        ),
    },
    {
        "faultName": "self_hosted_runner_label",
        "violationCode": "non-standard-ubuntu-runner",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"runs-on": "self-hosted"})),
    },
    {
        "faultName": "windows_runner_label",
        "violationCode": "non-standard-ubuntu-runner",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"runs-on": "windows-latest"})),
    },
    {
        "faultName": "runner_list_instead_of_string",
        "violationCode": "non-standard-ubuntu-runner",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"runs-on": ["ubuntu-latest"]})),
    },
    {
        "faultName": "checkout_ref_override_restored",
        "violationCode": "checkout-ref-overridden",
        "target": "contributor",
        "apply": _mutate_dict(_set_checkout_ref),
    },
    {
        "faultName": "timeout_above_30_minutes",
        "violationCode": "timeout-out-of-bounds",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"timeout-minutes": 31})),
    },
    {
        "faultName": "timeout_zero_invalid",
        "violationCode": "timeout-out-of-bounds",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"timeout-minutes": 0})),
    },
    {
        "faultName": "timeout_string_type",
        "violationCode": "timeout-out-of-bounds",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"timeout-minutes": "30"})),
    },
    {
        "faultName": "timeout_bool_type",
        "violationCode": "timeout-out-of-bounds",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"timeout-minutes": True})),
    },
    {
        "faultName": "action_floating_tag_pin",
        "violationCode": "action-not-full-sha",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _checkout_step(wf).update({"uses": "actions/checkout@v7"})
        ),
    },
    {
        "faultName": "action_short_sha_pin",
        "violationCode": "action-not-full-sha",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _setup_step(wf).update({"uses": "actions/setup-python@1234567"})
        ),
    },
    {
        "faultName": "action_uppercase_sha_pin",
        "violationCode": "action-not-full-sha",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _checkout_step(wf).update({"uses": "actions/checkout@" + "A" * 40})
        ),
    },
    {
        "faultName": "secrets_context_in_run_or_with",
        "violationCode": "secrets-reference",
        "target": "contributor",
        "apply": _mutate_dict(_set_token_secret),
    },
    {
        "faultName": "extra_default_local_ci_command",
        "violationCode": "check-command-mismatch",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _check_step(wf).update({"run": "python scripts/local_ci.py"})
        ),
    },
    {
        "faultName": "extra_eval_gate_run_step",
        "violationCode": "unexpected-step-or-command",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _steps_list(wf).insert(
                3, {"name": "Eval", "run": "python -m ballast.eval.gate"}
            )
        ),
    },
    {
        "faultName": "workflow_run_added_to_publish_workflow",
        "violationCode": "publish-unexpected-trigger",
        "target": "publish",
        "apply": _mutate_dict(_set_publish_workflow_run),
    },
    {
        "faultName": "workflow_run_on_contributor_workflow",
        "violationCode": "trigger-not-pull-request-only",
        "target": "contributor",
        "apply": _mutate_dict(_set_contributor_workflow_run),
    },
    {
        "faultName": "python_version_number_not_string",
        "violationCode": "python-version-invalid",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _setup_with(wf).update({"python-version": 3.11})),
    },
    {
        "faultName": "setup_python_step_removed",
        "violationCode": "setup-python-not-present",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _steps_list(wf).remove(_setup_step(wf))),
    },
    {
        "faultName": "checkout_step_removed",
        "violationCode": "checkout-not-present",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: _steps_list(wf).remove(_checkout_step(wf))),
    },
    {
        "faultName": "top_level_env_block_added",
        "violationCode": "forbidden-key-env",
        "target": "contributor",
        "apply": _mutate_dict(lambda wf: wf.update({"env": {"SOME_FLAG": "1"}})),
    },
    {
        "faultName": "pull_request_branch_filter_added",
        "violationCode": "trigger-not-pull-request-only",
        "target": "contributor",
        "apply": _mutate_dict(
            lambda wf: _triggers_mut(wf).update({"pull_request": {"branches": ["main"]}})
        ),
    },
]

_BASE_REASONABLE_EDITS: list[dict[str, Any]] = [
    {
        "editName": "checkout_action_sha_updated",
        "apply": _mutate_dict(
            lambda wf: _checkout_step(wf).update({"uses": "actions/checkout@" + "a" * 40})
        ),
    },
    {
        "editName": "setup_python_action_sha_updated",
        "apply": _mutate_dict(
            lambda wf: _setup_step(wf).update({"uses": "actions/setup-python@" + "b" * 40})
        ),
    },
    {
        "editName": "both_action_shas_updated",
        "apply": _mutate_dict(_update_both_shas),
    },
    {
        "editName": "timeout_minutes_15",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"timeout-minutes": 15})),
    },
    {
        "editName": "timeout_minutes_1_lower_bound",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"timeout-minutes": 1})),
    },
    {
        "editName": "timeout_minutes_30_upper_bound",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"timeout-minutes": 30})),
    },
    {
        "editName": "runner_ubuntu_24_04",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"runs-on": "ubuntu-24.04"})),
    },
    {
        "editName": "runner_ubuntu_22_04",
        "apply": _mutate_dict(lambda wf: _first_job(wf).update({"runs-on": "ubuntu-22.04"})),
    },
    {
        "editName": "python_version_3_12_and_step_name_updated",
        "apply": _mutate_dict(_update_py312_and_name),
    },
    {
        "editName": "python_version_3_13",
        "apply": _mutate_dict(lambda wf: _setup_with(wf).update({"python-version": "3.13"})),
    },
    {
        "editName": "plain_yaml_comment_added",
        "apply": _mutate_raw(lambda raw: "# Maintainer note about workflow policy\n" + raw),
    },
    {
        "editName": "checkout_step_name_reworded",
        "apply": _mutate_dict(
            lambda wf: _checkout_step(wf).update({"name": "Fetch pull request merge commit"})
        ),
    },
]


def _wrap_files_single(target_name: str, apply_fn: ApplyFn) -> FilesApplyFn:
    def apply_files(files: WorkflowFiles) -> WorkflowFiles:
        mut = copy.deepcopy(files)
        assert target_name in mut, f"missing {target_name} in workflow files"
        base_wf, base_raw = mut[target_name]
        mut_wf, mut_raw = apply_fn(base_wf, base_raw)
        mut[target_name] = (mut_wf, mut_raw)
        return mut

    return apply_files


def _mutate_files_dict(fn: Mutator) -> FilesApplyFn:
    return _wrap_files_single("contributor-checks.yml", _mutate_dict(fn))


def _add_virtual_workflow(filename: str, doc: dict[str, Any]) -> FilesApplyFn:
    def apply_files(files: WorkflowFiles) -> WorkflowFiles:
        mut = copy.deepcopy(files)
        raw = yaml.safe_dump(doc, sort_keys=False)
        parsed = _load_yaml_dict(raw)
        assert filename not in mut, f"virtual filename already present: {filename}"
        mut[filename] = (parsed, raw)
        return mut

    return apply_files


def _add_virtual_workflow_raw(filename: str, raw: str) -> FilesApplyFn:
    def apply_files(files: WorkflowFiles) -> WorkflowFiles:
        mut = copy.deepcopy(files)
        parsed = _load_yaml_dict(raw)
        assert filename not in mut, f"virtual filename already present: {filename}"
        mut[filename] = (parsed, raw)
        return mut

    return apply_files


_TRIGGER_PROBE_BODY = (
    "permissions:\n"
    "  contents: write\n"
    "jobs:\n"
    "  probe:\n"
    "    runs-on: ubuntu-latest\n"
    "    steps:\n"
    "      - name: Probe\n"
    "        run: echo probe\n"
)


def _trigger_probe_raw(trigger: str, form: str) -> str:
    if form == "word":
        on_part = f"on: {trigger}\n"
    elif form == "list":
        on_part = f"on: [{trigger}]\n"
    elif form == "mapping":
        on_part = f"on:\n  {trigger}: {{}}\n"
    else:
        raise ValueError(f"unexpected trigger form: {form}")
    return on_part + _TRIGGER_PROBE_BODY


def _extra_prt_doc() -> dict[str, Any]:
    return {
        "name": "extra pull request target",
        "on": {"pull_request_target": {"types": ["opened"]}},
        "permissions": {"contents": "write"},
        "jobs": {
            "run-fork": {
                "runs-on": "ubuntu-latest",
                "steps": [{"name": "Run fork script", "run": "echo run"}],
            }
        },
    }


def _simple_other_job() -> dict[str, Any]:
    return {
        "runs-on": "ubuntu-latest",
        "steps": [{"name": "Echo hello", "run": "echo hello"}],
    }


def _harmless_second_doc() -> dict[str, Any]:
    return {
        "name": "extra-safe",
        "on": {"push": {"branches": ["main"]}},
        "permissions": {"contents": "read"},
        "jobs": {"check": _simple_other_job()},
    }


def _set_outside_second_job(wf: dict[str, Any]) -> None:
    _sub_dict(wf, "jobs")["outside-extra"] = {
        "name": "outside extra",
        "runs-on": "ubuntu-latest",
        "steps": [
            {
                "name": "Outside action",
                "uses": "unknown-org/unknown-action@" + "e" * 40,
            }
        ],
    }


def _set_outside_extra_step(wf: dict[str, Any]) -> None:
    _steps_list(wf).append(
        {
            "name": "Outside extra step",
            "uses": "unknown-org/unknown-action@" + "e" * 40,
        }
    )


def _set_upload_artifact_step(wf: dict[str, Any]) -> None:
    _steps_list(wf).append(
        {
            "name": "Upload artifact",
            "uses": "actions/upload-artifact@" + "f" * 40,
            "with": {"name": "artifact-out", "path": "dist/"},
        }
    )


def _set_capitalized_checkout(wf: dict[str, Any]) -> None:
    _checkout_with(wf).update({"persist-credentials": True})
    _checkout_step(wf).update({"uses": "Actions/Checkout@" + "c" * 40})


def _set_shell_expr_step(wf: dict[str, Any]) -> None:
    _check_step(wf).update({"shell": "${{ matrix.shell }}"})


def _set_shell_hide_step(wf: dict[str, Any]) -> None:
    _find_step(wf, "pip install").update({"shell": "bash -c"})


def _set_working_dir_step(wf: dict[str, Any]) -> None:
    _check_step(wf).update({"working-directory": "subdir"})


def _set_job_defaults(wf: dict[str, Any]) -> None:
    _first_job(wf).update({"defaults": {"run": {"shell": "bash -e {0}"}}})


def _set_top_defaults(wf: dict[str, Any]) -> None:
    wf.update({"defaults": {"run": {"shell": "bash"}}})


def _set_job_container(wf: dict[str, Any]) -> None:
    _first_job(wf).update({"container": {"image": "node:20"}})


def _set_whole_secrets_input(wf: dict[str, Any]) -> None:
    _setup_with(wf).update({"python-version": "${{ secrets }}"})


def _set_token_github_token(wf: dict[str, Any]) -> None:
    _checkout_with(wf).update({"token": "${{ github.token }}"})


def _reorder_mapping_keys(wf: dict[str, Any]) -> None:
    top_items = list(wf.items())
    wf.clear()
    wf.update(reversed(top_items))
    job = _first_job(wf)
    j_items = list(job.items())
    job.clear()
    job.update(reversed(j_items))
    for step in _steps_list(wf):
        s_items = list(step.items())
        step.clear()
        step.update(reversed(s_items))
        w = step.get("with")
        if isinstance(w, dict):
            w_items = list(w.items())
            w.clear()
            w.update(reversed(w_items))


_NEW_FAULT_DEFS: list[dict[str, Any]] = [
    {
        "faultName": "second_file_pull_request_target_yml",
        "violationCode": "pull-request-target-present",
        "applyFiles": _add_virtual_workflow("extra-prt.yml", _extra_prt_doc()),
    },
    {
        "faultName": "second_file_pull_request_target_yaml",
        "violationCode": "pull-request-target-present",
        "applyFiles": _add_virtual_workflow("extra-prt.yaml", _extra_prt_doc()),
    },
    {
        "faultName": "outside_action_in_second_job",
        "violationCode": "action-not-allowed:unknown-org/unknown-action",
        "applyFiles": _mutate_files_dict(_set_outside_second_job),
    },
    {
        "faultName": "outside_action_extra_step",
        "violationCode": "action-not-allowed:unknown-org/unknown-action",
        "applyFiles": _mutate_files_dict(_set_outside_extra_step),
    },
    {
        "faultName": "upload_artifact_extra_step",
        "violationCode": "action-not-allowed:actions/upload-artifact",
        "applyFiles": _mutate_files_dict(_set_upload_artifact_step),
    },
    {
        "faultName": "capitalized_actions_checkout",
        "violationCode": "action-not-allowed:Actions/Checkout",
        "applyFiles": _mutate_files_dict(_set_capitalized_checkout),
    },
    {
        "faultName": "github_token_in_action_input",
        "violationCode": "github-token-reference",
        "applyFiles": _mutate_files_dict(_set_token_github_token),
    },
    {
        "faultName": "step_shell_expression",
        "violationCode": "step-key-not-allowed:shell",
        "applyFiles": _mutate_files_dict(_set_shell_expr_step),
    },
    {
        "faultName": "step_shell_hides_failures",
        "violationCode": "step-key-not-allowed:shell",
        "applyFiles": _mutate_files_dict(_set_shell_hide_step),
    },
    {
        "faultName": "step_working_directory_changed",
        "violationCode": "step-key-not-allowed:working-directory",
        "applyFiles": _mutate_files_dict(_set_working_dir_step),
    },
    {
        "faultName": "second_file_workflow_run",
        "violationCode": "workflow-run-outside-contributor",
        "applyFiles": _add_virtual_workflow(
            "extra-wfr.yml",
            {
                "name": "extra wfr",
                "on": {"workflow_run": {"types": ["completed"]}},
                "jobs": {"mirror": _simple_other_job()},
            },
        ),
    },
    {
        "faultName": "second_file_pull_request_with_write",
        "violationCode": "pull-request-outside-contributor",
        "applyFiles": _add_virtual_workflow(
            "extra-pr-write.yml",
            {
                "name": "extra pr write",
                "on": {"pull_request": {"types": ["opened"]}},
                "permissions": {"contents": "write"},
                "jobs": {"prjob": _simple_other_job()},
            },
        ),
    },
    {
        "faultName": "second_file_pull_request_plain",
        "violationCode": "pull-request-outside-contributor",
        "applyFiles": _add_virtual_workflow(
            "extra-pr-plain.yml",
            {
                "name": "extra pr plain",
                "on": ["pull_request"],
                "jobs": {"prplain": _simple_other_job()},
            },
        ),
    },
    {
        "faultName": "job_defaults_hides_failures",
        "violationCode": "defaults-key-present",
        "applyFiles": _mutate_files_dict(_set_job_defaults),
    },
    {
        "faultName": "top_level_defaults",
        "violationCode": "defaults-key-present",
        "applyFiles": _mutate_files_dict(_set_top_defaults),
    },
    {
        "faultName": "job_outside_container",
        "violationCode": "job-key-not-allowed:container",
        "applyFiles": _mutate_files_dict(_set_job_container),
    },
    {
        "faultName": "whole_secrets_object_to_input",
        "violationCode": "secrets-reference",
        "applyFiles": _mutate_files_dict(_set_whole_secrets_input),
    },
]

FAULT_CASES: list[dict[str, Any]] = []
for _base_fault in _BASE_FAULT_CASES:
    _b_target = str(_base_fault["target"])
    _b_file = "publish-pypi.yml" if _b_target == "publish" else "contributor-checks.yml"
    FAULT_CASES.append(
        {
            "faultName": str(_base_fault["faultName"]),
            "violationCode": str(_base_fault["violationCode"]),
            "target": "workflows",
            "applyFiles": _wrap_files_single(_b_file, cast("ApplyFn", _base_fault["apply"])),
        }
    )
FAULT_CASES.extend(_NEW_FAULT_DEFS)


_TRIGGER_FAULT_SPECS: list[tuple[str, str, str]] = [
    (f"{trig}_{form}", trig, form)
    for trig in (
        "issue_comment",
        "issues",
        "pull_request_review",
        "pull_request_review_comment",
    )
    for form in ("word", "list", "mapping")
] + [
    (f"unknown_trigger_{form}", UNKNOWN_TRIGGER_VALUE, form) for form in ("word", "list", "mapping")
]

_TRIGGER_FAULT_DEFS: list[dict[str, Any]] = [
    {
        "faultName": fault_name,
        "violationCode": f"other-file-trigger-not-allowed:{trigger}",
        "applyFiles": _add_virtual_workflow_raw(
            "extra-trigger-probe.yml", _trigger_probe_raw(trigger, form)
        ),
    }
    for fault_name, trigger, form in _TRIGGER_FAULT_SPECS
]

_EXTENSION_FAULT_DEFS: list[dict[str, Any]] = [
    {
        "faultName": "second_file_pull_request_target_upper_yml",
        "violationCode": "pull-request-target-present",
        "applyFiles": _add_virtual_workflow_raw(
            "extra-upper.YML",
            "on:\n  pull_request_target:\n    types: [opened]\n" + _TRIGGER_PROBE_BODY,
        ),
    },
    {
        "faultName": "second_file_issue_comment_mixed_yaml",
        "violationCode": "other-file-trigger-not-allowed:issue_comment",
        "applyFiles": _add_virtual_workflow_raw(
            "extra-mixed.YaMl", _trigger_probe_raw("issue_comment", "word")
        ),
    },
]

FAULT_CASES.extend(_TRIGGER_FAULT_DEFS)
FAULT_CASES.extend(_EXTENSION_FAULT_DEFS)

_NEW_EDIT_DEFS: list[dict[str, Any]] = [
    {
        "editName": "timeout_minutes_10",
        "applyFiles": _mutate_files_dict(lambda wf: _first_job(wf).update({"timeout-minutes": 10})),
    },
    {
        "editName": "runner_ubuntu_26_04",
        "applyFiles": _mutate_files_dict(
            lambda wf: _first_job(wf).update({"runs-on": "ubuntu-26.04"})
        ),
    },
    {
        "editName": "settings_order_reordered",
        "applyFiles": _mutate_files_dict(_reorder_mapping_keys),
    },
    {
        "editName": "harmless_second_workflow",
        "applyFiles": _add_virtual_workflow("extra-safe.yml", _harmless_second_doc()),
    },
    {
        "editName": "harmless_second_workflow_yaml",
        "applyFiles": _add_virtual_workflow("extra-safe.yaml", _harmless_second_doc()),
    },
]

REASONABLE_EDITS: list[dict[str, Any]] = [
    {
        "editName": str(_base_edit["editName"]),
        "applyFiles": _wrap_files_single(
            "contributor-checks.yml", cast("ApplyFn", _base_edit["apply"])
        ),
    }
    for _base_edit in _BASE_REASONABLE_EDITS
]
REASONABLE_EDITS.extend(_NEW_EDIT_DEFS)
REASONABLE_EDITS.extend(
    [
        {
            "editName": "harmless_second_workflow_schedule",
            "applyFiles": _add_virtual_workflow_raw(
                "extra-schedule.yml",
                'on:\n  schedule:\n    - cron: "0 0 * * *"\n'
                "permissions:\n  contents: read\n"
                "jobs:\n  sched:\n    runs-on: ubuntu-latest\n    steps:\n"
                "      - name: Echo schedule\n        run: echo schedule\n",
            ),
        },
        {
            "editName": "harmless_second_workflow_upper_yml",
            "applyFiles": _add_virtual_workflow_raw(
                "harmless-extra.YML",
                "on: push\npermissions:\n  contents: read\n"
                "jobs:\n  pushjob:\n    runs-on: ubuntu-latest\n    steps:\n"
                "      - name: Echo push\n        run: echo push\n",
            ),
        },
    ]
)


def _load_yaml_dict(text: str) -> dict[str, Any]:
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return cast("dict[str, Any]", loaded)


def _read_contributor_base() -> tuple[dict[str, Any], str]:
    raw = (ROOT / ".github" / "workflows" / "contributor-checks.yml").read_text(encoding="utf-8")
    return _load_yaml_dict(raw), raw


def _read_publish_base() -> tuple[dict[str, Any], str]:
    raw = (ROOT / ".github" / "workflows" / "publish-pypi.yml").read_text(encoding="utf-8")
    return _load_yaml_dict(raw), raw


def _read_contributing() -> str:
    return (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")


def _read_all_workflow_files() -> WorkflowFiles:
    wf_dir = ROOT / ".github" / "workflows"
    paths = sorted(
        [p for p in wf_dir.iterdir() if p.is_file() and p.suffix.lower() in (".yml", ".yaml")],
        key=lambda p: p.name,
    )
    out: WorkflowFiles = {}
    for p in paths:
        raw = p.read_text(encoding="utf-8")
        out[p.name] = (_load_yaml_dict(raw), raw)
    return out


def test_real_contributor_workflow_passes_rules() -> None:
    wf, raw = _read_contributor_base()
    assert check_workflow_rules(wf, raw) == []


def test_real_workflows_all_files_pass_combined_rules() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    expected_names = {
        p.name for p in wf_dir.iterdir() if p.is_file() and p.suffix.lower() in (".yml", ".yaml")
    }
    files = _read_all_workflow_files()
    assert set(files.keys()) == expected_names
    assert {"contributor-checks.yml", "publish-pypi.yml"} <= set(files.keys())
    assert check_all_workflows_rules(files) == []
    c_wf, c_raw = _read_contributor_base()
    p_wf, p_raw = _read_publish_base()
    assert check_workflow_rules(c_wf, c_raw) == []
    assert check_publish_workflow_rules(p_wf, p_raw) == []


def test_on_block_handles_all_key_forms() -> None:
    expected = {"pull_request": None}
    assert _on_block({"on": expected}) == expected
    assert _on_block({True: expected}) == expected
    assert _on_block({"true": expected}) == expected
    assert _on_block({}) is None
    assert _trigger_names({"on": "pull_request"}) == {"pull_request"}
    assert _trigger_names({"on": ["push", "pull_request"]}) == {"push", "pull_request"}
    assert _trigger_names({True: {"pull_request_target": None}}) == {"pull_request_target"}

    wf, raw = _read_contributor_base()
    wf_any = cast("dict[Any, Any]", wf)
    assert True in wf_any or "on" in wf_any
    assert _on_block(wf) == expected

    quoted_raw = _replace_once(raw, "on:\n  pull_request:\n", "'on':\n  pull_request:\n")
    quoted_wf = _load_yaml_dict(quoted_raw)
    quoted_any = cast("dict[Any, Any]", quoted_wf)
    assert "on" in quoted_any and True not in quoted_any
    assert _on_block(quoted_wf) == expected
    assert check_workflow_rules(quoted_wf, quoted_raw) == []

    dumped = yaml.safe_dump(wf, sort_keys=False)
    dumped_wf = _load_yaml_dict(dumped)
    assert _on_block(dumped_wf) == expected
    assert check_workflow_rules(dumped_wf, dumped) == []


def test_checkout_tests_merge_result_with_no_ref_override() -> None:
    wf, _ = _read_contributor_base()
    checkout_with = _with_mut(_checkout_step(wf))
    assert "ref" not in checkout_with
    assert checkout_with.get("persist-credentials") is False
    depth = checkout_with.get("fetch-depth")
    assert type(depth) is int and depth == 0
    assert checkout_with == {"persist-credentials": False, "fetch-depth": 0}


def test_checkout_ref_override_is_rejected() -> None:
    wf, raw = _read_contributor_base()
    mut_wf, mut_raw = _mutate_dict(_set_checkout_ref)(wf, raw)
    violations = check_workflow_rules(mut_wf, mut_raw)
    assert "checkout-ref-overridden" in violations


def test_publish_workflow_trigger_protection_preserved() -> None:
    wf, raw = _read_publish_base()
    assert check_publish_workflow_rules(wf, raw) == []
    triggers = _on_block(wf)
    assert isinstance(triggers, dict)
    assert set(triggers.keys()) == {"release", "workflow_dispatch"}
    assert "workflow_run" not in triggers

    wheel_test_src = Path(__file__).with_name("test_wheel_packaging.py").read_text(encoding="utf-8")
    assert "def test_publish_pypi_workflow_security_structure" in wheel_test_src


def test_publish_workflow_run_fault_reports_both_publish_codes() -> None:
    wf, raw = _read_publish_base()
    mut_wf, mut_raw = _mutate_dict(_set_publish_workflow_run)(wf, raw)
    violations = check_publish_workflow_rules(mut_wf, mut_raw)
    assert "publish-unexpected-trigger" in violations
    assert "publish-workflow-run-present" in violations

    files = _read_all_workflow_files()
    files["publish-pypi.yml"] = (mut_wf, mut_raw)
    combined = check_all_workflows_rules(files)
    assert "workflow-run-outside-contributor" in combined
    assert "publish-unexpected-trigger" in combined


def test_contributing_md_passes_rules() -> None:
    text = _read_contributing()
    assert check_contributing_rules(text) == []
    assert "merge conflict" in text.lower()
    assert "outside contributors" in text.lower()
    assert "approv" in text.lower()
    assert "python scripts/local_ci.py --contributor" in text
    assert "github actions is not used" not in text.lower()


def test_contributing_rejects_em_and_en_dashes() -> None:
    text = _read_contributing()
    for dash in ("\u2014", "\u2013"):
        mut = _replace_once(text, "A read-only, secretless", f"A read-only{dash}secretless")
        assert mut != text
        assert "contributing-em-or-en-dash" in check_contributing_rules(mut)


def test_contributing_rejects_stale_claims() -> None:
    text = _read_contributing()
    anchor = "1. A read-only, secretless GitHub Actions workflow runs"
    no_pr_claim = _replace_once(text, anchor, "No workflow runs on pull requests. " + anchor)
    assert no_pr_claim != text
    assert "contributing-stale-no-workflow-claim" in check_contributing_rules(no_pr_claim)

    no_auto_claim = _replace_once(text, anchor, "Do not expect automatic checks here. " + anchor)
    assert "contributing-stale-no-workflow-claim" in check_contributing_rules(no_auto_claim)

    no_actions = _replace_once(text, anchor, "GitHub Actions is not used. " + anchor)
    assert no_actions != text
    assert "contributing-stale-actions-not-used" in check_contributing_rules(no_actions)


def test_contributing_requires_outside_approval_and_merge_conflict_note() -> None:
    text = _read_contributing()
    no_outside = _replace_once(text, "outside contributors", "first-time contributors")
    assert no_outside != text and "outside contributors" not in no_outside
    assert "contributing-missing-outside-approval" in check_contributing_rules(no_outside)

    no_conflict = _replace_once(text, "merge conflict", "branch sync issue")
    assert no_conflict != text and "merge conflict" not in no_conflict.lower()
    assert "contributing-missing-merge-conflict-note" in check_contributing_rules(no_conflict)

    no_approv = _replace_once(text, "approve a run", "start a run")
    assert no_approv != text and "approv" not in no_approv.lower()
    assert "contributing-missing-outside-approval" in check_contributing_rules(no_approv)


def test_contributing_requires_command_and_maintainer_review() -> None:
    text = _read_contributing()
    no_cmd = text.replace(_CHECK_CMD, "python scripts/local_ci.py")
    assert no_cmd != text and _CHECK_CMD not in no_cmd
    assert "contributing-missing-command" in check_contributing_rules(no_cmd)

    no_leak = text.replace("leak scan", "private audit")
    assert no_leak != text and "leak scan" not in no_leak.lower()
    assert "contributing-missing-maintainer-review" in check_contributing_rules(no_leak)

    no_lock = text.replace("BALLAST_STRICT_LOCK", "STRICT_LOCK_SETTING")
    assert no_lock != text and "BALLAST_STRICT_LOCK" not in no_lock
    assert "contributing-missing-maintainer-review" in check_contributing_rules(no_lock)


def test_workflow_rejects_bad_pin_timeout_and_nested_if() -> None:
    wf, raw = _read_contributor_base()

    bad_pin_wf, bad_pin_raw = _mutate_dict(
        lambda m: _checkout_step(m).update({"uses": "garbage-ref-without-pin"})
    )(wf, raw)
    assert "action-not-full-sha" in check_workflow_rules(bad_pin_wf, bad_pin_raw)

    neg_timeout_wf, neg_timeout_raw = _mutate_dict(
        lambda m: _first_job(m).update({"timeout-minutes": -1})
    )(wf, raw)
    assert "timeout-out-of-bounds" in check_workflow_rules(neg_timeout_wf, neg_timeout_raw)

    no_timeout_wf, no_timeout_raw = _mutate_dict(
        lambda m: _first_job(m).pop("timeout-minutes", None)
    )(wf, raw)
    assert "timeout-out-of-bounds" in check_workflow_rules(no_timeout_wf, no_timeout_raw)

    nested_if_wf, nested_if_raw = _mutate_dict(
        lambda m: _first_job(m).update({"strategy": {"matrix": {"include": [{"if": "false"}]}}})
    )(wf, raw)
    assert "forbidden-key-if" in check_workflow_rules(nested_if_wf, nested_if_raw)


def test_workflow_malformed_inputs_return_lists_without_raising() -> None:
    bad_values: list[Any] = [[], "not-a-mapping", None]
    for bad_wf in bad_values:
        result = check_workflow_rules(cast("Any", bad_wf), "not: [valid")
        assert isinstance(result, list) and result and all(isinstance(v, str) for v in result)
        pub_result = check_publish_workflow_rules(cast("Any", bad_wf), "not: [valid")
        assert (
            isinstance(pub_result, list)
            and pub_result
            and all(isinstance(v, str) for v in pub_result)
        )

    malformed = _load_yaml_dict("jobs:\n  bad:\n    steps: not-a-list\n")
    codes = check_workflow_rules(malformed, "jobs:\n  bad:\n    steps: not-a-list\n")
    assert isinstance(codes, list) and codes

    empty_all = check_all_workflows_rules({})
    assert isinstance(empty_all, list) and empty_all == ["contributor-workflow-missing"]


def test_publishing_approval_setting_wording_is_universal() -> None:
    pub_text = (ROOT / "PUBLISHING.md").read_text(encoding="utf-8")
    norm = " ".join(pub_text.split())
    clause = (
        "may run on GitHub, and depending on the repository's approval setting, "
        "without your approval"
    )
    assert clause in norm
    assert "returning contributor" not in pub_text.lower()


def test_workflow_rules_use_exact_case_action_identity() -> None:
    wf, raw = _read_contributor_base()
    assert _is_checkout_step({"uses": "actions/checkout@" + "a" * 40}) is True
    assert _is_checkout_step({"uses": "Actions/Checkout@" + "a" * 40}) is False

    cap_wf, cap_raw = _mutate_dict(_set_capitalized_checkout)(wf, raw)
    codes = check_workflow_rules(cap_wf, cap_raw)
    assert "action-not-allowed:Actions/Checkout" in codes
    assert "checkout-not-present" in codes

    pin_sha_wf, pin_sha_raw = _mutate_dict(
        lambda m: _checkout_step(m).update({"uses": "other-org/checkout@" + "a" * 40})
    )(wf, raw)
    assert "action-not-allowed:other-org/checkout" in check_workflow_rules(pin_sha_wf, pin_sha_raw)


@pytest.mark.parametrize("case", FAULT_CASES, ids=[c["faultName"] for c in FAULT_CASES])
def test_workflow_fault_caught_by_rule(case: dict[str, Any]) -> None:
    files = _read_all_workflow_files()
    apply_fn = cast("FilesApplyFn", case["applyFiles"])
    mut_files = apply_fn(files)
    violations = check_all_workflows_rules(mut_files)
    expected = case["violationCode"]
    assert isinstance(expected, str) and expected
    assert isinstance(violations, list) and len(violations) > 0
    assert all(isinstance(v, str) for v in violations)
    assert (
        expected in violations
    ), f"fault {case['faultName']} expected {expected} but got {violations}"


@pytest.mark.parametrize("edit", REASONABLE_EDITS, ids=[e["editName"] for e in REASONABLE_EDITS])
def test_reasonable_edits_pass_rules(edit: dict[str, Any]) -> None:
    files = _read_all_workflow_files()
    apply_fn = cast("FilesApplyFn", edit["applyFiles"])
    mut_files = apply_fn(files)
    violations = check_all_workflows_rules(mut_files)
    assert violations == [], f"reasonable edit {edit['editName']} failed rules: {violations}"
