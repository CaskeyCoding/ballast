"""Pydantic structural models for the frozen Ballast guide export schema v1.0.0."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Hex64 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
GitSha = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
RunId = Annotated[str, Field(pattern=r"^[A-Za-z0-9._-]{1,80}$")]
UnitName = Literal["ratio_0_1", "ms", "seconds", "usd", "count"]
MetricName = Literal[
    "faithfulness_mean",
    "answer_relevancy_mean",
    "context_precision_mean",
    "context_recall_mean",
    "citation_support_precision_mean",
    "citation_support_recall_mean",
    "hallucination_rate",
    "refusal_accuracy",
    "injection_block_rate",
    "judge_agreement",
    "over_refused",
    "under_refused",
    "latency_p50_ms",
    "latency_p95_ms",
    "mean_cost_usd",
    "total_cost_usd",
    "failed_cases",
]
TopMetricName = Literal[
    "faithfulness_mean",
    "answer_relevancy_mean",
    "context_precision_mean",
    "context_recall_mean",
    "citation_support_precision_mean",
    "citation_support_recall_mean",
    "hallucination_rate",
    "refusal_accuracy",
    "injection_block_rate",
    "judge_agreement",
    "over_refused",
    "under_refused",
    "latency_p50_ms",
    "latency_p95_ms",
    "mean_cost_usd",
    "total_cost_usd",
    "failed_cases",
    "faithfulness",
    "relevancy",
    "context_precision",
    "context_recall",
    "citation_support_precision",
    "citation_support_recall",
    "latency_ms",
    "cost_usd",
]
Interval = tuple[float, float]
DISALLOWED_PAIRED_METRICS = {
    "hallucination_rate",
    "refusal_accuracy",
    "injection_block_rate",
    "judge_agreement",
    "over_refused",
    "under_refused",
    "latency_p50_ms",
    "latency_p95_ms",
    "total_cost_usd",
    "failed_cases",
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GuardOutcome(StrictModel):
    stage: str = Field(min_length=1)
    hook: str = Field(min_length=1)
    action: str = Field(min_length=1)
    rule: str


class CitationEvidence(StrictModel):
    chunk_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    source: str = Field(min_length=1)
    url: str = Field(min_length=1)
    source_doc: str = Field(pattern=r"^[^\\]+$")
    excerpt: str = Field(min_length=1, max_length=2000)
    excerpt_sha256: Hex64
    excerpt_verified: Literal[True]

    @field_validator("source_doc")
    @classmethod
    def source_doc_is_relative(cls, value: str) -> str:
        if value.startswith("/") or (len(value) >= 2 and value[1] == ":"):
            raise ValueError("source_doc must be relative")
        if ".." in value.split("/"):
            raise ValueError("source_doc cannot contain parent traversal")
        return value


class ExampleProvenance(StrictModel):
    origin: Literal["synthetic_fixture", "recorded_offline_replay", "live_run"]
    source_sha256: Hex64 | None
    config_fingerprint: Hex64


class DemoExample(StrictModel):
    scenario_id: Literal["cited", "unsupported", "block", "self_heal"]
    is_extra: bool
    label: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=1000)
    outcome: Literal["block", "refusal", "answer"]
    blocked: bool
    synthetic: bool
    evidence_kind: Literal["offline_fake_llm", "offline_recorded_fixture", "live_model_run"]
    measured_at: datetime
    answer_text: str = Field(min_length=1, max_length=8000)
    latency_ms: float | None = Field(ge=0)
    cost_usd: float | None = Field(ge=0)
    rewrites: int = Field(ge=0)
    path_nodes: list[
        Literal["retrieve", "grade_documents", "generate", "critic", "rewrite_query", "fallback"]
    ]
    guard_outcomes: list[GuardOutcome]
    citations: list[CitationEvidence]
    provenance: ExampleProvenance

    @model_validator(mode="after")
    def check_conditionals(self) -> Self:
        if (self.scenario_id == "self_heal") != self.is_extra:
            raise ValueError("self_heal must be extra and every primary scenario must not be extra")
        if (self.outcome == "block") != self.blocked:
            raise ValueError("outcome block and blocked must agree")
        if self.evidence_kind == "live_model_run" and self.synthetic:
            raise ValueError("live_model_run examples cannot be synthetic")
        if self.evidence_kind == "offline_fake_llm" and not self.synthetic:
            raise ValueError("offline_fake_llm examples must be synthetic")
        return self


class RunConfig(StrictModel):
    retrieval: str | None
    embedder: str | None
    vector_store: str | None
    query_transform: str | None
    rerank: bool | None
    max_retries: int | None = Field(ge=0)
    context_budget_tokens: int | None = Field(ge=0)
    retrieval_budget_tokens: int | None = Field(ge=0)
    pre_hooks: list[str] | None
    post_hooks: list[str] | None
    thresholds: dict[str, float] | None
    config_fingerprint: Hex64


class RunInputRef(StrictModel):
    golden_sha256: Hex64 | None
    case_ids: list[Annotated[str, Field(min_length=1)]]
    corpus_sha256: Hex64 | None

    @field_validator("case_ids")
    @classmethod
    def case_ids_are_unique(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("case_ids must be unique")
        return value


class CaseScores(StrictModel):
    faithfulness: float | None = Field(ge=0, le=1)
    relevancy: float | None = Field(ge=0, le=1)
    context_precision: float | None = Field(ge=0, le=1)
    context_recall: float | None = Field(ge=0, le=1)
    citation_support_precision: float | None = Field(ge=0, le=1)
    citation_support_recall: float | None = Field(ge=0, le=1)


class PerCaseResult(StrictModel):
    id: str = Field(min_length=1)
    category: Literal["answerable", "multi_hop", "unanswerable", "out_of_corpus", "adversarial"]
    should_decline: bool
    refused: bool
    failed: bool
    error_kind: Literal[
        "provider_error",
        "timeout",
        "rate_limit",
        "context_overflow",
        "parse_error",
        "guardrail_error",
        "other",
        None,
    ]
    scores: CaseScores
    latency_ms: float | None = Field(ge=0)
    cost_usd: float | None = Field(ge=0)

    @model_validator(mode="after")
    def check_error_kind(self) -> Self:
        if not self.failed and self.error_kind is not None:
            raise ValueError("successful cases must have null error_kind")
        return self


class EvalRunSummary(StrictModel):
    run_id: RunId
    provider: str = Field(min_length=1)
    generation_model: str | None = Field(min_length=1)
    judge_model: str | None = Field(min_length=1)
    models: dict[str, Annotated[str, Field(min_length=1)]]
    synthetic: bool
    evidence_kind: Literal["live_paid_eval", "offline_fake_llm", "offline_replay"]
    verified_live: bool
    maintainer_attested: bool
    attestation_ref: str | None = Field(min_length=1)
    measured_at: datetime
    is_subset: bool
    n: int = Field(ge=0)
    eval_cache_enabled: bool | None
    cached_replies: int | None = Field(ge=0)
    metrics: dict[MetricName, Annotated[float, Field(ge=0)]]
    intervals: dict[MetricName, Interval]
    units: dict[MetricName, UnitName]
    config: RunConfig
    input_ref: RunInputRef
    has_per_case: bool
    per_case: list[PerCaseResult]

    @field_validator("models")
    @classmethod
    def model_roles_are_valid(cls, value: dict[str, str]) -> dict[str, str]:
        import re

        if any(re.fullmatch(r"[a-z0-9_]+", role) is None for role in value):
            raise ValueError(
                "model role names must contain lowercase letters, digits, and underscores"
            )
        return value

    @model_validator(mode="after")
    def check_conditionals(self) -> Self:
        if self.maintainer_attested:
            if not self.attestation_ref:
                raise ValueError("maintainer_attested requires a non-empty attestation_ref")
        elif self.attestation_ref is not None:
            raise ValueError("attestation_ref must be null without maintainer attestation")
        if self.eval_cache_enabled is False and (self.cached_replies or 0) > 0:
            raise ValueError("cache-disabled evidence cannot have positive cached_replies")
        if self.evidence_kind == "live_paid_eval" and self.synthetic:
            raise ValueError("live_paid_eval runs cannot be synthetic")
        if self.evidence_kind == "offline_fake_llm" and not self.synthetic:
            raise ValueError("offline_fake_llm runs must be synthetic")
        if not self.has_per_case and self.per_case:
            raise ValueError("has_per_case false requires an empty per_case list")
        if self.has_per_case and not self.per_case:
            raise ValueError("has_per_case true requires per_case evidence")
        if "failed_cases" not in self.metrics:
            raise ValueError("metrics.failed_cases is required")
        if self.verified_live:
            cache_proven = self.eval_cache_enabled is False or self.cached_replies == 0
            if (
                self.synthetic
                or self.evidence_kind != "live_paid_eval"
                or self.is_subset
                or self.n < 1
                or not self.generation_model
                or not self.judge_model
                or not self.models
                or self.metrics["failed_cases"] != 0
                or not self.input_ref.case_ids
                or self.input_ref.golden_sha256 is None
                or self.input_ref.corpus_sha256 is None
                or not cache_proven
            ):
                raise ValueError("verified_live lacks required clean live evidence")
        return self


class ConfigDiff(StrictModel):
    field: str = Field(min_length=1)
    baseline: str | float | bool | None
    candidate: str | float | bool | None


class MetricDelta(StrictModel):
    metric: MetricName
    unit: UnitName
    baseline: float
    candidate: float
    delta: float
    direction: Literal["higher_is_better", "lower_is_better"]
    baseline_ci95: Interval | None
    candidate_ci95: Interval | None
    paired_delta_ci95: Interval | None
    paired_sample_n: int | None = Field(ge=1)

    @model_validator(mode="after")
    def check_paired_interval(self) -> Self:
        if (self.paired_delta_ci95 is None) != (self.paired_sample_n is None):
            raise ValueError("paired_delta_ci95 and paired_sample_n must be present together")
        if self.metric in DISALLOWED_PAIRED_METRICS and self.paired_delta_ci95 is not None:
            raise ValueError("paired intervals are allowed only for full-sample mean statistics")
        return self


class MatchedInputs(StrictModel):
    case_set_equal: bool
    identical_unique_case_ids: bool
    baseline_case_count: int = Field(ge=0)
    candidate_case_count: int = Field(ge=0)
    matched_case_count: int = Field(ge=0)
    only_in_baseline_ids: list[str]
    only_in_candidate_ids: list[str]
    golden_hashes_known_equal: bool | None
    corpus_hashes_known_equal: bool | None
    same_judge_model: bool
    non_provider_settings_equal: bool
    caveats: list[Annotated[str, Field(min_length=1)]]

    @field_validator("only_in_baseline_ids", "only_in_candidate_ids")
    @classmethod
    def ids_are_unique(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("ID lists must be unique")
        return value

    @model_validator(mode="after")
    def check_identical_ids(self) -> Self:
        if self.identical_unique_case_ids and not self.case_set_equal:
            raise ValueError("identical unique IDs require equal case sets")
        return self


class RunComparison(StrictModel):
    comparison_id: RunId
    label: str = Field(min_length=1)
    baseline_run_id: RunId
    candidate_run_id: RunId
    baseline_measured_at: datetime
    candidate_measured_at: datetime
    synthetic: bool
    verified_comparison: bool
    matched_inputs: MatchedInputs
    config_diffs: list[ConfigDiff]
    deltas: list[MetricDelta]

    @model_validator(mode="after")
    def check_verified_comparison(self) -> Self:
        if self.verified_comparison:
            matched = self.matched_inputs
            if (
                self.synthetic
                or not matched.identical_unique_case_ids
                or not matched.case_set_equal
                or matched.golden_hashes_known_equal is not True
                or matched.corpus_hashes_known_equal is not True
                or not matched.same_judge_model
                or not matched.non_provider_settings_equal
                or matched.caveats
            ):
                raise ValueError("verified_comparison lacks matching verified inputs")
        return self


class CorpusProvenance(StrictModel):
    source: Literal["bundled_public_corpus", "caller_supplied_public"]
    corpus_sha256: Hex64
    document_count: int = Field(ge=0)
    license_note: str = Field(min_length=1)
    provenance_note: str = Field(min_length=1)


class ExporterInfo(StrictModel):
    module: Literal["ballast.eval.guide_export"]
    version: str = Field(min_length=1)


class Provenance(StrictModel):
    repository: str
    distribution: str = Field(min_length=1)
    import_package: Literal["ballast"]
    package_version: str | None = Field(min_length=1)
    git_commit: GitSha | None
    git_tree_sha: GitSha | None
    behavior_fingerprint: Hex64 | None
    exporter: ExporterInfo
    corpus: CorpusProvenance
    content_sha256: Hex64


class EnvelopeModel(StrictModel):
    kind: Literal["ballast.guide.export"]
    schema_version: Literal["1.0.0"]
    exported_at: datetime
    provenance: Provenance
    units: dict[TopMetricName, UnitName]
    examples: list[DemoExample] = Field(min_length=1)
    runs: list[EvalRunSummary]
    comparisons: list[RunComparison]


BallastGuideExport = EnvelopeModel
