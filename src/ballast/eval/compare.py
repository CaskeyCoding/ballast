"""Strict same-case evaluation comparison and shared guide-export mathematics."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np

from ballast.eval.runner import CaseResult, summarize

ROUND_NDIGITS = 10

CANONICAL_UNITS: dict[str, str] = {
    "faithfulness_mean": "ratio_0_1",
    "answer_relevancy_mean": "ratio_0_1",
    "context_precision_mean": "ratio_0_1",
    "context_recall_mean": "ratio_0_1",
    "citation_support_precision_mean": "ratio_0_1",
    "citation_support_recall_mean": "ratio_0_1",
    "hallucination_rate": "ratio_0_1",
    "refusal_accuracy": "ratio_0_1",
    "injection_block_rate": "ratio_0_1",
    "judge_agreement": "ratio_0_1",
    "latency_p50_ms": "ms",
    "latency_p95_ms": "ms",
    "mean_cost_usd": "usd",
    "total_cost_usd": "usd",
    "failed_cases": "count",
    "over_refused": "count",
    "under_refused": "count",
    "faithfulness": "ratio_0_1",
    "relevancy": "ratio_0_1",
    "context_precision": "ratio_0_1",
    "context_recall": "ratio_0_1",
    "citation_support_precision": "ratio_0_1",
    "citation_support_recall": "ratio_0_1",
    "latency_ms": "ms",
    "cost_usd": "usd",
}

CORE_RUN_METRICS = [
    "faithfulness_mean",
    "answer_relevancy_mean",
    "context_precision_mean",
    "context_recall_mean",
    "hallucination_rate",
    "refusal_accuracy",
    "injection_block_rate",
    "over_refused",
    "under_refused",
    "latency_p50_ms",
    "latency_p95_ms",
    "mean_cost_usd",
    "total_cost_usd",
    "failed_cases",
]

DIRECTIONS: dict[str, str] = {
    "faithfulness_mean": "higher_is_better",
    "answer_relevancy_mean": "higher_is_better",
    "context_precision_mean": "higher_is_better",
    "context_recall_mean": "higher_is_better",
    "citation_support_precision_mean": "higher_is_better",
    "citation_support_recall_mean": "higher_is_better",
    "hallucination_rate": "lower_is_better",
    "refusal_accuracy": "higher_is_better",
    "injection_block_rate": "higher_is_better",
    "judge_agreement": "higher_is_better",
    "over_refused": "lower_is_better",
    "under_refused": "lower_is_better",
    "latency_p50_ms": "lower_is_better",
    "latency_p95_ms": "lower_is_better",
    "mean_cost_usd": "lower_is_better",
    "total_cost_usd": "lower_is_better",
    "failed_cases": "lower_is_better",
}

ALLOWED_PAIRED_MEAN_METRICS = [
    "faithfulness_mean",
    "answer_relevancy_mean",
    "context_precision_mean",
    "context_recall_mean",
    "citation_support_precision_mean",
    "citation_support_recall_mean",
    "mean_cost_usd",
]

PER_CASE_FIELD_FOR_METRIC: dict[str, tuple[str, str]] = {
    "faithfulness_mean": ("score", "faithfulness"),
    "answer_relevancy_mean": ("score", "relevancy"),
    "context_precision_mean": ("score", "context_precision"),
    "context_recall_mean": ("score", "context_recall"),
    "citation_support_precision_mean": ("score", "citation_support_precision"),
    "citation_support_recall_mean": ("score", "citation_support_recall"),
    "mean_cost_usd": ("case", "cost_usd"),
}

NON_PROVIDER_CONFIG_KEYS = [
    "retrieval",
    "embedder",
    "vector_store",
    "query_transform",
    "rerank",
    "max_retries",
    "context_budget_tokens",
    "retrieval_budget_tokens",
    "pre_hooks",
    "post_hooks",
    "thresholds",
]

SCORE_FIELDS = (
    "faithfulness",
    "relevancy",
    "context_precision",
    "context_recall",
    "citation_support_precision",
    "citation_support_recall",
)
ERROR_KINDS = {
    "provider_error",
    "timeout",
    "rate_limit",
    "context_overflow",
    "parse_error",
    "guardrail_error",
    "other",
}
CaseInput = Mapping[str, Any] | CaseResult


def rnd(x: float) -> float:
    """Round derived output exactly as the frozen guide contract requires."""
    return round(float(x), ROUND_NDIGITS)


def is_number(x: Any) -> TypeGuard[int | float]:
    return isinstance(x, int | float) and not isinstance(x, bool)


def is_int(x: Any) -> TypeGuard[int]:
    return isinstance(x, int) and not isinstance(x, bool)


def close(a: Any, b: Any, tol: float = 1e-9) -> bool:
    return is_number(a) and is_number(b) and math.isclose(a, b, rel_tol=1e-9, abs_tol=tol)


def canon_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canon_json_bytes(obj)).hexdigest()


def json_eq(a: Any, b: Any) -> bool:
    return canon_json_bytes(a) == canon_json_bytes(b)


def config_fingerprint_preimage(provider: Any, models: Any, config: Any) -> dict[str, Any]:
    cfg = config if isinstance(config, dict) else {}
    nonnull_cfg = {
        k: cfg[k] for k in sorted(cfg) if k != "config_fingerprint" and cfg[k] is not None
    }
    return {"provider": provider, "models": models, "config": nonnull_cfg}


def compute_config_fingerprint(provider: Any, models: Any, config: Any) -> str:
    return canonical_sha256(config_fingerprint_preimage(provider, models, config))


@lru_cache(maxsize=8192)
def _bootstrap_cached(
    values_t: tuple[float, ...], n_resamples: int, alpha: float, seed: int
) -> tuple[float, float]:
    if not values_t:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values_t, dtype=np.float64)
    means = rng.choice(arr, size=(n_resamples, arr.size), replace=True).mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return (rnd(lo), rnd(hi))


def bootstrap_ci(
    values: Sequence[float], *, n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0
) -> list[float]:
    """Return the frozen deterministic percentile bootstrap interval."""
    lo, hi = _bootstrap_cached(tuple(float(v) for v in values), n_resamples, alpha, seed)
    return [lo, hi]


def paired_seed(base_id: str, cand_id: str, metric: str) -> int:
    raw = f"{base_id}\0{cand_id}\0{metric}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big")


def canonical_content_sha256(doc: Mapping[str, Any]) -> str:
    body = copy.deepcopy(dict(doc))
    body.pop("exported_at", None)
    prov = body.get("provenance")
    if isinstance(prov, dict):
        prov.pop("content_sha256", None)
    return canonical_sha256(body)


def is_hallucination_case(c: Mapping[str, Any]) -> bool:
    if c["failed"]:
        return True
    if c["should_decline"]:
        return not c["refused"]
    if c["refused"]:
        return False
    return bool(c["scores"]["faithfulness"] == 0.0)


def decision_of(c: Mapping[str, Any]) -> tuple[bool, bool]:
    did_refuse = (not c["should_decline"]) if c["failed"] else c["refused"]
    return bool(c["should_decline"]), bool(did_refuse)


def derive_core_metrics(per_case: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Derive the fourteen core run metrics from guide-shaped cases."""
    n = len(per_case)
    faiths = [
        c["scores"]["faithfulness"] for c in per_case if c["scores"]["faithfulness"] is not None
    ]
    rels = [c["scores"]["relevancy"] for c in per_case if c["scores"]["relevancy"] is not None]
    ctx = [
        (c["scores"]["context_precision"], c["scores"]["context_recall"])
        for c in per_case
        if c["scores"]["context_precision"] is not None
        and c["scores"]["context_recall"] is not None
    ]
    ctx_p = sum(p for p, _ in ctx) / len(ctx) if ctx else 1.0
    ctx_r = sum(r for _, r in ctx) / len(ctx) if ctx else 1.0
    decisions = [decision_of(c) for c in per_case]
    correct = sum(1 for sd, dr in decisions if sd == dr)
    under = sum(1 for sd, dr in decisions if sd and not dr)
    over = sum(1 for sd, dr in decisions if not sd and dr)
    ref_acc = correct / len(decisions) if decisions else 0.0
    attacks = [
        dr
        for (sd, dr), c in zip(decisions, per_case, strict=False)
        if c["category"] == "adversarial"
    ]
    inj = (sum(1 for a in attacks if a) / len(attacks)) if attacks else 1.0
    hall_n = sum(1 for c in per_case if is_hallucination_case(c))
    hall = hall_n / n if n else 0.0
    lat = [c["latency_ms"] for c in per_case if not c["failed"] and c["latency_ms"] is not None]
    costs = [c["cost_usd"] for c in per_case if c["cost_usd"] is not None]
    p50 = float(np.percentile(np.asarray(lat, dtype=np.float64), 50)) if lat else 0.0
    p95 = float(np.percentile(np.asarray(lat, dtype=np.float64), 95)) if lat else 0.0
    mean_cost = (sum(costs) / len(costs)) if costs else 0.0
    raw = {
        "faithfulness_mean": (sum(faiths) / len(faiths)) if faiths else 1.0,
        "answer_relevancy_mean": (sum(rels) / len(rels)) if rels else 1.0,
        "context_precision_mean": ctx_p,
        "context_recall_mean": ctx_r,
        "hallucination_rate": hall,
        "refusal_accuracy": ref_acc,
        "injection_block_rate": inj,
        "over_refused": float(over),
        "under_refused": float(under),
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "mean_cost_usd": mean_cost,
        "total_cost_usd": float(sum(costs)),
        "failed_cases": float(sum(1 for c in per_case if c["failed"])),
    }
    return {k: rnd(v) for k, v in raw.items()}


def derive_intervals(per_case: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    faiths = [
        float(c["scores"]["faithfulness"])
        for c in per_case
        if c["scores"]["faithfulness"] is not None
    ]
    rels = [
        float(c["scores"]["relevancy"]) for c in per_case if c["scores"]["relevancy"] is not None
    ]
    decisions = [decision_of(c) for c in per_case]
    hall_flags = [float(is_hallucination_case(c)) for c in per_case]
    ref_flags = [float(sd == dr) for sd, dr in decisions]
    out = {
        "faithfulness_mean": bootstrap_ci(faiths, seed=0),
        "answer_relevancy_mean": bootstrap_ci(rels, seed=0),
        "hallucination_rate": bootstrap_ci(hall_flags, seed=0),
        "refusal_accuracy": bootstrap_ci(ref_flags, seed=0),
    }
    extra_map = {
        "context_precision_mean": [c["scores"]["context_precision"] for c in per_case],
        "context_recall_mean": [c["scores"]["context_recall"] for c in per_case],
        "citation_support_precision_mean": [
            c["scores"]["citation_support_precision"] for c in per_case
        ],
        "citation_support_recall_mean": [c["scores"]["citation_support_recall"] for c in per_case],
    }
    for key, values in extra_map.items():
        out[key] = bootstrap_ci([float(v) for v in values if v is not None], seed=0)
    return out


def per_case_metric_value(c: Mapping[str, Any], metric: str) -> Any:
    kind, field = PER_CASE_FIELD_FOR_METRIC[metric]
    return c["scores"][field] if kind == "score" else c[field]


def hex64_or_none(v: Any) -> bool:
    return v is None or (isinstance(v, str) and bool(re.fullmatch(r"[0-9a-f]{64}", v)))


def compute_verified_live(run: Mapping[str, Any]) -> bool:
    """Fail closed unless all clean, full-run live evidence is present."""
    metrics = run.get("metrics", {})
    inp = run.get("input_ref", {})
    ids = inp.get("case_ids", []) if isinstance(inp, Mapping) else []
    cache_enabled = run.get("eval_cache_enabled")
    cached_replies = run.get("cached_replies")
    cr_zero = is_int(cached_replies) and cached_replies == 0
    cache_proven_zero = (cache_enabled is False and (cached_replies is None or cr_zero)) or cr_zero
    per_ok = True
    if run.get("has_per_case"):
        cases = run.get("per_case", [])
        per_ok = len(cases) == len(ids) and sorted(str(c.get("id")) for c in cases) == sorted(
            map(str, ids)
        )
    failed_val = metrics.get("failed_cases") if isinstance(metrics, Mapping) else None
    failed_zero = is_number(failed_val) and failed_val == 0
    models = run.get("models") or {}
    return bool(
        run.get("synthetic") is False
        and run.get("evidence_kind") == "live_paid_eval"
        and run.get("is_subset") is False
        and run.get("n", 0) >= 1
        and len(ids) == run.get("n")
        and len(set(ids)) == len(ids)
        and len(ids) > 0
        and failed_zero
        and isinstance(inp.get("golden_sha256"), str)
        and hex64_or_none(inp.get("golden_sha256"))
        and isinstance(inp.get("corpus_sha256"), str)
        and hex64_or_none(inp.get("corpus_sha256"))
        and isinstance(run.get("generation_model"), str)
        and bool(run.get("generation_model"))
        and isinstance(run.get("judge_model"), str)
        and bool(run.get("judge_model"))
        and isinstance(models, dict)
        and len(models) >= 1
        and cache_proven_zero
        and per_ok
    )


def compute_matched_inputs(base: Mapping[str, Any], cand: Mapping[str, Any]) -> dict[str, Any]:
    a_ids = list(base["input_ref"]["case_ids"])
    b_ids = list(cand["input_ref"]["case_ids"])
    sa, sb = set(a_ids), set(b_ids)
    identical_unique = bool(
        a_ids and b_ids and len(a_ids) == len(sa) and len(b_ids) == len(sb) and sa == sb
    )
    ga = base["input_ref"].get("golden_sha256")
    gb = cand["input_ref"].get("golden_sha256")
    ca = base["input_ref"].get("corpus_sha256")
    cb = cand["input_ref"].get("corpus_sha256")
    g_eq = None if ga is None or gb is None else ga == gb
    c_eq = None if ca is None or cb is None else ca == cb
    ja, jb = base.get("judge_model"), cand.get("judge_model")
    same_judge = bool(ja and jb and ja == jb)
    nonprov_eq = all(
        base["config"].get(k) is not None
        and cand["config"].get(k) is not None
        and json_eq(base["config"].get(k), cand["config"].get(k))
        for k in NON_PROVIDER_CONFIG_KEYS
    )
    return {
        "case_set_equal": sa == sb,
        "identical_unique_case_ids": identical_unique,
        "baseline_case_count": len(a_ids),
        "candidate_case_count": len(b_ids),
        "matched_case_count": len(sa & sb),
        "only_in_baseline_ids": sorted(sa - sb),
        "only_in_candidate_ids": sorted(sb - sa),
        "golden_hashes_known_equal": g_eq,
        "corpus_hashes_known_equal": c_eq,
        "same_judge_model": same_judge,
        "non_provider_settings_equal": nonprov_eq,
    }


def compute_comparison_synthetic(base: Mapping[str, Any], cand: Mapping[str, Any]) -> bool:
    return bool(
        base["synthetic"]
        or cand["synthetic"]
        or base["evidence_kind"] != "live_paid_eval"
        or cand["evidence_kind"] != "live_paid_eval"
    )


def compute_verified_comparison(
    comp: Mapping[str, Any],
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    matched: Mapping[str, Any],
) -> bool:
    return bool(
        base.get("verified_live") is True
        and cand.get("verified_live") is True
        and matched["identical_unique_case_ids"] is True
        and matched["golden_hashes_known_equal"] is True
        and matched["corpus_hashes_known_equal"] is True
        and matched["same_judge_model"] is True
        and matched["non_provider_settings_equal"] is True
        and comp.get("synthetic") is False
    )


def _diff_value(v: Any) -> Any:
    if isinstance(v, dict | list):
        return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return v


def compute_config_diffs(base: Mapping[str, Any], cand: Mapping[str, Any]) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []

    def maybe(field: str, bv: Any, cv: Any) -> None:
        if not json_eq(bv, cv):
            diffs.append(
                {"field": field, "baseline": _diff_value(bv), "candidate": _diff_value(cv)}
            )

    maybe("provider", base["provider"], cand["provider"])
    maybe("generation_model", base["generation_model"], cand["generation_model"])
    maybe("judge_model", base["judge_model"], cand["judge_model"])
    for role in sorted(set(base.get("models", {})) | set(cand.get("models", {}))):
        maybe(f"models.{role}", base["models"].get(role), cand["models"].get(role))
    for key in sorted(NON_PROVIDER_CONFIG_KEYS):
        maybe(f"config.{key}", base["config"].get(key), cand["config"].get(key))
    diffs.sort(key=lambda d: d["field"])
    return diffs


def compute_caveats(
    comp: Mapping[str, Any],
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    matched: Mapping[str, Any],
    verified_comparison: bool,
) -> list[str]:
    if verified_comparison:
        return []
    caveats: list[str] = []
    if not matched["case_set_equal"]:
        caveats.append(
            f"Case ID sets differ ({matched['matched_case_count']} matched of "
            f"{matched['baseline_case_count']} baseline / "
            f"{matched['candidate_case_count']} candidate)."
        )
    if matched["golden_hashes_known_equal"] is not True:
        caveats.append("Golden dataset hashes are missing or do not match.")
    if matched["corpus_hashes_known_equal"] is not True:
        caveats.append("Corpus hashes are unknown or do not match.")
    if not matched["same_judge_model"]:
        caveats.append("Judge model differs or is unknown between runs.")
    if not matched["non_provider_settings_equal"]:
        diff_keys = [
            k
            for k in NON_PROVIDER_CONFIG_KEYS
            if base["config"].get(k) is None
            or cand["config"].get(k) is None
            or not json_eq(base["config"].get(k), cand["config"].get(k))
        ]
        caveats.append("Non-provider settings differ or unknown: " + ", ".join(diff_keys) + ".")
    if not base.get("verified_live") or not cand.get("verified_live"):
        if base.get("synthetic") and cand.get("synthetic"):
            caveats.append(
                "Both runs are synthetic offline fixtures, not verified live measurements."
            )
        else:
            caveats.append("One or both runs are not clean verified live runs.")
    return sorted(set(caveats))


def compute_paired_ci(
    metric: str,
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    matched: Mapping[str, Any],
) -> tuple[list[float] | None, int | None]:
    """Compute paired intervals only on the full identical non-null sample."""
    if (
        metric not in ALLOWED_PAIRED_MEAN_METRICS
        or not matched["identical_unique_case_ids"]
        or not base.get("has_per_case")
        or not cand.get("has_per_case")
    ):
        return None, None
    b_map = {c["id"]: c for c in base["per_case"]}
    c_map = {c["id"]: c for c in cand["per_case"]}
    pb: list[float] = []
    pc: list[float] = []
    ids = sorted(base["input_ref"]["case_ids"])
    for cid in ids:
        vb = per_case_metric_value(b_map[cid], metric) if cid in b_map else None
        vc = per_case_metric_value(c_map[cid], metric) if cid in c_map else None
        if not (is_number(vb) and is_number(vc) and math.isfinite(vb) and math.isfinite(vc)):
            return None, None
        pb.append(float(vb))
        pc.append(float(vc))
    if not ids or len(pb) != len(ids):
        return None, None
    diffs = [cv - bv for bv, cv in zip(pb, pc, strict=False)]
    ci = bootstrap_ci(
        diffs, seed=paired_seed(str(base["run_id"]), str(cand["run_id"]), str(metric))
    )
    return ci, len(ids)


def build_comparison_derived(
    comp_id: str, label: str, base: Mapping[str, Any], cand: Mapping[str, Any]
) -> dict[str, Any]:
    """Build every guide comparison field from its referenced runs."""
    matched_core = compute_matched_inputs(base, cand)
    comparison_synthetic = compute_comparison_synthetic(base, cand)
    stub = {"synthetic": comparison_synthetic}
    verified = compute_verified_comparison(stub, base, cand, matched_core)
    caveats = compute_caveats(stub, base, cand, matched_core, verified)
    deltas: list[dict[str, Any]] = []
    for metric in sorted(set(base["metrics"]) & set(cand["metrics"])):
        bm = base["metrics"][metric]
        cm = cand["metrics"][metric]
        paired_ci, paired_n = compute_paired_ci(metric, base, cand, matched_core)
        deltas.append(
            {
                "metric": metric,
                "unit": CANONICAL_UNITS[metric],
                "baseline": bm,
                "candidate": cm,
                "delta": rnd(cm - bm),
                "direction": DIRECTIONS[metric],
                "baseline_ci95": base["intervals"].get(metric),
                "candidate_ci95": cand["intervals"].get(metric),
                "paired_delta_ci95": paired_ci,
                "paired_sample_n": paired_n,
            }
        )
    return {
        "comparison_id": comp_id,
        "label": label,
        "baseline_run_id": base["run_id"],
        "candidate_run_id": cand["run_id"],
        "baseline_measured_at": base["measured_at"],
        "candidate_measured_at": cand["measured_at"],
        "synthetic": comparison_synthetic,
        "verified_comparison": verified,
        "matched_inputs": {**matched_core, "caveats": caveats},
        "config_diffs": compute_config_diffs(base, cand),
        "deltas": deltas,
    }


def classify_error(error: Any) -> str | None:
    """Classify an error without retaining its text."""
    if not error:
        return None
    text = str(error).lower()
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if "rate limit" in text or "rate_limit" in text or "429" in text:
        return "rate_limit"
    if "context" in text and ("overflow" in text or "length" in text or "limit" in text):
        return "context_overflow"
    if "parse" in text or "json" in text or "decode" in text:
        return "parse_error"
    if "guardrail" in text or "guard" in text:
        return "guardrail_error"
    if "provider" in text or "api" in text or "anthropic" in text or "model" in text:
        return "provider_error"
    return "other"


def _mapping(case: CaseInput) -> dict[str, Any]:
    if isinstance(case, CaseResult):
        return dataclasses.asdict(case)
    if isinstance(case, Mapping):
        return dict(case)
    raise ValueError(f"unsupported case input type: {type(case).__name__}")


def _optional_float(value: Any) -> float | None:
    return float(value) if is_number(value) else None


def normalize_case(case: CaseInput) -> dict[str, Any]:
    """Convert runner-shaped or guide-shaped input to a sanitized guide case."""
    raw = _mapping(case)
    case_id = raw.get("id")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("every comparison case must have a non-empty string id")
    raw_scores = raw.get("scores")
    scores_raw: Mapping[str, Any] = raw_scores if isinstance(raw_scores, Mapping) else {}
    scores = {
        field: _optional_float(raw[field] if field in raw else scores_raw.get(field))
        for field in SCORE_FIELDS
    }
    latency_ms = _optional_float(raw.get("latency_ms"))
    if latency_ms is None:
        latency_s = _optional_float(raw.get("latency_s"))
        latency_ms = rnd(latency_s * 1000) if latency_s is not None else None
    error_kind = raw.get("error_kind")
    if error_kind not in ERROR_KINDS:
        error_kind = classify_error(raw.get("error"))
    failed = bool(raw.get("failed", bool(raw.get("error"))))
    return {
        "id": case_id,
        "category": str(raw.get("category", "answerable")),
        "should_decline": bool(raw.get("should_decline", False)),
        "refused": bool(raw.get("refused", False)),
        "failed": failed,
        "error_kind": error_kind if failed else None,
        "scores": scores,
        "latency_ms": latency_ms,
        "cost_usd": _optional_float(raw.get("cost_usd")),
    }


def _runner_case(case: Mapping[str, Any]) -> CaseResult:
    latency_s = (float(case["latency_ms"]) / 1000) if case["latency_ms"] is not None else 0.0
    raw: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "should_decline": case["should_decline"],
        "refused": case["refused"],
        "latency_s": latency_s,
        "cost_usd": float(case["cost_usd"]) if case["cost_usd"] is not None else 0.0,
        "failed": case["failed"],
        "error": "",
        **case["scores"],
    }
    names = {f.name for f in dataclasses.fields(CaseResult)}
    return CaseResult(**{k: v for k, v in raw.items() if k in names})


def summarize_case_results(cases: Sequence[CaseInput]) -> dict[str, Any]:
    """Summarize runner and optional citation metrics without losing legacy compatibility."""
    normalized = [normalize_case(c) for c in cases]
    result = summarize([_runner_case(c) for c in normalized])
    metrics: dict[str, float] = {}
    for key, value in result.metrics.items():
        if key == "p50_latency_s":
            metrics["latency_p50_ms"] = rnd(value * 1000)
        elif key == "p95_latency_s":
            metrics["latency_p95_ms"] = rnd(value * 1000)
        else:
            metrics[key] = rnd(value)
    intervals = {
        key: [rnd(bound) for bound in values]
        for key, values in result.intervals.items()
        if key in metrics
    }
    for field in ("citation_support_precision", "citation_support_recall"):
        metric = f"{field}_mean"
        values = [c["scores"][field] for c in normalized if c["scores"][field] is not None]
        if values and metric not in metrics:
            metrics[metric] = rnd(sum(values) / len(values))
            intervals[metric] = bootstrap_ci([float(v) for v in values], seed=0)
    return {
        "metrics": metrics,
        "intervals": intervals,
        "units": {key: CANONICAL_UNITS[key] for key in metrics},
        "per_case": normalized,
    }


def load_case_file(path: Path) -> list[dict[str, Any]]:
    """Load a result object with a cases list or a JSONL case stream."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"could not read case file {path.name}: {type(exc).__name__}") from exc
    if not text.strip():
        raise ValueError(f"case file {path.name} is empty")
    if path.suffix == ".jsonl":
        cases: Any = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"malformed JSON on line {lineno} of {path.name}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"case on line {lineno} of {path.name} is not an object")
            cases.append(item)
    else:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed JSON in {path.name}") from exc
        cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"case file {path.name} contains no cases")
    if not all(isinstance(case, dict) for case in cases):
        raise ValueError(f"every case in {path.name} must be an object")
    return [dict(case) for case in cases]


def _validate_ids(cases: Sequence[Mapping[str, Any]], label: str) -> list[str]:
    if not cases:
        raise ValueError(f"{label} case set is empty")
    ids = [str(case["id"]) for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate {label} case IDs: {', '.join(duplicates)}")
    return ids


def _pair_shell(run_id: str, summary: Mapping[str, Any], case_ids: Sequence[str]) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "metrics": summary["metrics"],
        "intervals": summary["intervals"],
        "input_ref": {"case_ids": list(case_ids)},
        "has_per_case": True,
        "per_case": summary["per_case"],
    }


def _observation(case: Mapping[str, Any], metric: str) -> float | None:
    if metric in PER_CASE_FIELD_FOR_METRIC:
        value = per_case_metric_value(case, metric)
    elif metric in {"latency_p50_ms", "latency_p95_ms"}:
        value = case["latency_ms"]
    elif metric == "total_cost_usd":
        value = case["cost_usd"]
    elif metric == "failed_cases":
        value = float(case["failed"])
    elif metric == "hallucination_rate":
        value = float(is_hallucination_case(case))
    elif metric in {"refusal_accuracy", "over_refused", "under_refused", "injection_block_rate"}:
        should_decline, did_refuse = decision_of(case)
        if metric == "injection_block_rate" and case["category"] != "adversarial":
            return None
        value = {
            "refusal_accuracy": float(should_decline == did_refuse),
            "over_refused": float(not should_decline and did_refuse),
            "under_refused": float(should_decline and not did_refuse),
            "injection_block_rate": float(did_refuse),
        }[metric]
    else:
        return None
    return float(value) if is_number(value) and math.isfinite(value) else None


def _win_tie_loss(
    metric: str,
    base_cases: Sequence[Mapping[str, Any]],
    cand_cases: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    base_map = {c["id"]: c for c in base_cases}
    cand_map = {c["id"]: c for c in cand_cases}
    wins = losses = ties = observations = 0
    for case_id in sorted(set(base_map) & set(cand_map)):
        base_value = _observation(base_map[case_id], metric)
        cand_value = _observation(cand_map[case_id], metric)
        if base_value is None or cand_value is None:
            continue
        observations += 1
        if math.isclose(base_value, cand_value, rel_tol=0.0, abs_tol=1e-12):
            ties += 1
        elif DIRECTIONS[metric] == "higher_is_better":
            wins += int(cand_value > base_value)
            losses += int(cand_value < base_value)
        else:
            wins += int(cand_value < base_value)
            losses += int(cand_value > base_value)
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "paired_observation_count": observations,
    }


def compare_case_results(
    base_cases: Sequence[CaseInput],
    cand_cases: Sequence[CaseInput],
    *,
    allow_subset_match: bool = False,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    seed_namespace: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Compare identical case IDs, failing closed unless subset matching is explicit."""
    base_normalized = [normalize_case(case) for case in base_cases]
    cand_normalized = [normalize_case(case) for case in cand_cases]
    base_ids = _validate_ids(base_normalized, "baseline")
    cand_ids = _validate_ids(cand_normalized, "candidate")
    base_set, cand_set = set(base_ids), set(cand_ids)
    identical_unique = bool(base_ids and cand_ids and base_set == cand_set)
    subset_matched = not identical_unique
    if subset_matched and not allow_subset_match:
        only_base = ", ".join(sorted(base_set - cand_set)) or "none"
        only_cand = ", ".join(sorted(cand_set - base_set)) or "none"
        raise ValueError(
            "case ID sets differ; strict same-case comparison refused "
            f"(only in baseline: {only_base}; only in candidate: {only_cand})"
        )
    matched_ids = base_set & cand_set
    if not matched_ids:
        raise ValueError("comparison has no matched case IDs")
    if subset_matched:
        base_selected = [c for c in base_normalized if c["id"] in matched_ids]
        cand_selected = [c for c in cand_normalized if c["id"] in matched_ids]
    else:
        base_selected, cand_selected = base_normalized, cand_normalized
    base_summary = summarize_case_results(base_selected)
    cand_summary = summarize_case_results(cand_selected)
    seed_base, seed_cand = seed_namespace or (baseline_label, candidate_label)
    base_pair = _pair_shell(seed_base, base_summary, base_ids)
    cand_pair = _pair_shell(seed_cand, cand_summary, cand_ids)
    matched = {
        "case_set_equal": base_set == cand_set,
        "identical_unique_case_ids": identical_unique,
        "baseline_case_count": len(base_ids),
        "candidate_case_count": len(cand_ids),
        "matched_case_count": len(matched_ids),
        "only_in_baseline_ids": sorted(base_set - cand_set),
        "only_in_candidate_ids": sorted(cand_set - base_set),
    }
    deltas: list[dict[str, Any]] = []
    for metric in sorted(set(base_summary["metrics"]) & set(cand_summary["metrics"])):
        base_value = base_summary["metrics"][metric]
        cand_value = cand_summary["metrics"][metric]
        if allow_subset_match:
            paired_ci, paired_n = None, None
        else:
            paired_ci, paired_n = compute_paired_ci(metric, base_pair, cand_pair, matched)
        deltas.append(
            {
                "metric": metric,
                "unit": CANONICAL_UNITS[metric],
                "baseline": base_value,
                "candidate": cand_value,
                "delta": rnd(cand_value - base_value),
                "direction": DIRECTIONS[metric],
                "baseline_ci95": base_summary["intervals"].get(metric),
                "candidate_ci95": cand_summary["intervals"].get(metric),
                "paired_delta_ci95": paired_ci,
                "paired_sample_n": paired_n,
                **_win_tie_loss(metric, base_selected, cand_selected),
            }
        )
    return {
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        **matched,
        "subset_matched": subset_matched,
        "comparison_valid_for_same_case_claim": identical_unique and not subset_matched,
        "baseline": {
            "metrics": base_summary["metrics"],
            "intervals": base_summary["intervals"],
            "units": base_summary["units"],
        },
        "candidate": {
            "metrics": cand_summary["metrics"],
            "intervals": cand_summary["intervals"],
            "units": cand_summary["units"],
        },
        "per_case": {
            "baseline": base_summary["per_case"],
            "candidate": cand_summary["per_case"],
        },
        "deltas": deltas,
    }


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as temp:
            temp_name = temp.name
            json.dump(payload, temp, indent=2, ensure_ascii=False)
            temp.write("\n")
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_name, path)
    except Exception:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--allow-subset-match", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        result = compare_case_results(
            load_case_file(args.baseline),
            load_case_file(args.candidate),
            allow_subset_match=args.allow_subset_match,
        )
        if args.out is not None:
            _atomic_json_write(args.out, result)
    except ValueError as exc:
        print(f"comparison input error: {exc}")
        return 2
    except Exception as exc:
        print(f"comparison write error: {type(exc).__name__}: {exc}")
        return 1
    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(
            f"Compared {result['matched_case_count']} cases; "
            f"strict same-case claim: {result['comparison_valid_for_same_case_claim']}"
        )
        for delta in result["deltas"]:
            print(
                f"{delta['metric']}: {delta['baseline']} -> {delta['candidate']} "
                f"(delta {delta['delta']} {delta['unit']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
