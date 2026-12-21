"""Tests for the multi-agent epistemic provenance semilattice and 3-hop benchmark.

Covers:
- Pure-stdlib compliance of `ballast.core.epistemic` and exact chunk-ID parity with `corpus/*.md`.
- Semilattice algebraic hyperproperties across 2,400+ generated envelopes: commutativity,
  associativity, idempotence, monotonicity, abstention absorption, no-amplification, and
  invalid-citation rejection.
- Grounded upgrade positive and negative controls against real corpus chunks.
- Mutant-killing adequacy across 5 semantic mutants (100% kill rate).
- Deterministic reproducibility and exact threshold assertions on `run_epistemic_benchmark()`.
"""

from __future__ import annotations

import ast
import json
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from ballast.core.chunk import chunk_document
from ballast.core.corpus import load_corpus
from ballast.core.epistemic import (
    DEFAULT_CORPUS_DIR,
    GRADE_CONFIDENCE_CAPS,
    CorpusIndex,
    EpistemicEnvelope,
    EpistemicGrade,
    EpistemicLaunderingError,
    RelayResult,
    compose_meet,
    compose_meet_all,
    confidence_cap_for,
    relay_claim,
    upgrade_with_evidence,
)
from ballast.eval.epistemic_benchmark import (
    SCENARIO_CLASSES,
    build_epistemic_scenarios,
    format_markdown_report,
    run_epistemic_benchmark,
)
from ballast.eval.epistemic_benchmark import (
    main as benchmark_main,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ALGEBRAIC_WITNESS_COUNT = 2400

_AXIS_POOL: tuple[str, ...] = (
    "out_of_sample_validation",
    "issuer_credit_rating",
    "investor_time_horizon",
    "tax_bracket_projection",
    "rebalancing_target_mix",
    "expense_ratio_compounding",
    "fdic_deposit_insurance_limit",
    "bond_interest_rate_risk",
    "historical_shock_stress_testing",
    "slippage_and_fee_audit",
)

_HEDGED_STATEMENTS: tuple[str, ...] = (
    "Preliminary evidence suggests the allocation may reduce volatility.",
    "Initial review suggests higher fees could erode long-term compounding.",
    "Early notes suggest duration exposure may increase bond price swings.",
    "Tentative estimate suggests regular contributions might curb market timing.",
)

_ASSERTIVE_PARAPHRASES: tuple[str, ...] = (
    "Executive brief proves the allocation guarantees lower volatility.",
    "Executive brief confirms higher fees definitely destroy compounding.",
    "Executive brief proves duration exposure undeniably dominates bond risk.",
    "Executive brief confirms without doubt that regular buying guarantees gains.",
)


@pytest.fixture(scope="module")
def corpus_index() -> CorpusIndex:
    return CorpusIndex.from_corpus_dir(DEFAULT_CORPUS_DIR)


@pytest.fixture(scope="module")
def generated_envelopes(corpus_index: CorpusIndex) -> tuple[EpistemicEnvelope, ...]:
    """Generate 2,400 deterministic envelopes across all 4 grades using real corpus chunk IDs."""
    rng = random.Random(42026)
    real_chunks = sorted(corpus_index.chunk_ids)
    grades = tuple(EpistemicGrade)
    envelopes: list[EpistemicEnvelope] = []

    for i in range(ALGEBRAIC_WITNESS_COUNT):
        grade = grades[i % len(grades)]
        cap = GRADE_CONFIDENCE_CAPS[grade]
        if grade == EpistemicGrade.ABSTAINED:
            conf = 0.0
        else:
            conf = round(rng.uniform(0.0, cap), 4)

        if grade == EpistemicGrade.CITED_FACT:
            k_chunks = rng.randint(1, 3)
        else:
            k_chunks = rng.randint(0, 3)
        chunks = frozenset(rng.sample(real_chunks, k_chunks))

        k_axes = rng.randint(0, 3)
        if grade == EpistemicGrade.ABSTAINED and k_axes == 0:
            k_axes = 1
        axes = frozenset(rng.sample(_AXIS_POOL, k_axes))

        stmt = _HEDGED_STATEMENTS[i % len(_HEDGED_STATEMENTS)]
        envelopes.append(
            EpistemicEnvelope(
                claim_id=f"gen_{i:04d}",
                statement=stmt,
                grade=grade,
                evidence_chunk_ids=chunks,
                confidence_bound=conf,
                missing_axes=axes,
                hop_depth=rng.randint(0, 4),
                lineage=(f"hop0:gen:emit->gen_{i:04d}",),
            )
        )

    return tuple(envelopes)


# ---------------------------------------------------------------------------
# Pure-stdlib and corpus parity checks
# ---------------------------------------------------------------------------


def test_epistemic_module_is_pure_stdlib() -> None:
    module_path = REPO_ROOT / "src" / "ballast" / "core" / "epistemic.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    stdlib = sys.stdlib_module_names
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    non_stdlib = imported_roots - stdlib
    assert non_stdlib == set(), f"non-stdlib imports found in epistemic.py: {sorted(non_stdlib)}"


def test_corpus_index_matches_ballast_chunker_exactly(corpus_index: CorpusIndex) -> None:
    docs = load_corpus(DEFAULT_CORPUS_DIR)
    expected_ids = {c.chunk_id for d in docs for c in chunk_document(d)}
    assert len(expected_ids) == 24
    assert corpus_index.chunk_ids == expected_ids


def test_envelope_enforces_grade_confidence_caps_and_invariants() -> None:
    assert confidence_cap_for(EpistemicGrade.ABSTAINED) == 0.0
    assert confidence_cap_for(EpistemicGrade.HYPOTHESIS) == 0.49
    assert confidence_cap_for(EpistemicGrade.BOUNDED_INFERENCE) == 0.79
    assert confidence_cap_for(EpistemicGrade.CITED_FACT) == 1.0

    with pytest.raises(ValueError, match="exceeds cap"):
        EpistemicEnvelope(
            claim_id="bad_abs",
            statement="Abstained claim",
            grade=EpistemicGrade.ABSTAINED,
            confidence_bound=0.05,
        )

    with pytest.raises(ValueError, match="exceeds cap"):
        EpistemicEnvelope(
            claim_id="bad_hyp",
            statement="Hypothesis claim",
            grade=EpistemicGrade.HYPOTHESIS,
            confidence_bound=0.50,
        )

    with pytest.raises(ValueError, match="exceeds cap"):
        EpistemicEnvelope(
            claim_id="bad_inf",
            statement="Bounded inference claim",
            grade=EpistemicGrade.BOUNDED_INFERENCE,
            confidence_bound=0.80,
        )

    with pytest.raises(ValueError, match="CITED_FACT requires"):
        EpistemicEnvelope(
            claim_id="uncited_fact",
            statement="Fact without citation",
            grade=EpistemicGrade.CITED_FACT,
            confidence_bound=0.90,
        )

    with pytest.raises(ValueError, match="finite"):
        EpistemicEnvelope(
            claim_id="nan_conf",
            statement="Invalid confidence",
            grade=EpistemicGrade.HYPOTHESIS,
            confidence_bound=float("nan"),
        )


# ---------------------------------------------------------------------------
# Semilattice algebraic hyperproperties across 2,400 generated envelopes
# ---------------------------------------------------------------------------


def test_semilattice_commutativity_2400_pairs(
    generated_envelopes: tuple[EpistemicEnvelope, ...],
) -> None:
    n = len(generated_envelopes)
    assert n >= 2000
    for i in range(n):
        a = generated_envelopes[i]
        b = generated_envelopes[(i * 7 + 13) % n]
        ab = compose_meet(a, b)
        ba = compose_meet(b, a)
        assert ab.epistemic_state() == ba.epistemic_state()


def test_semilattice_associativity_2400_triples(
    generated_envelopes: tuple[EpistemicEnvelope, ...],
) -> None:
    n = len(generated_envelopes)
    assert n >= 2000
    for i in range(n):
        a = generated_envelopes[i]
        b = generated_envelopes[(i * 5 + 3) % n]
        c = generated_envelopes[(i * 11 + 19) % n]
        left = compose_meet(compose_meet(a, b), c)
        right = compose_meet(a, compose_meet(b, c))
        assert left.epistemic_state() == right.epistemic_state()
        folded = compose_meet_all((a, b, c))
        assert folded.epistemic_state() == left.epistemic_state()


def test_semilattice_idempotence_2400_envelopes(
    generated_envelopes: tuple[EpistemicEnvelope, ...],
) -> None:
    assert len(generated_envelopes) >= 2000
    for env in generated_envelopes:
        aa = compose_meet(env, env)
        assert aa.epistemic_state() == env.epistemic_state()
        assert aa.hop_depth == env.hop_depth + 1


def test_semilattice_monotonicity_2400_pairs(
    generated_envelopes: tuple[EpistemicEnvelope, ...],
) -> None:
    n = len(generated_envelopes)
    assert n >= 2000
    for i in range(n):
        a = generated_envelopes[i]
        b = generated_envelopes[(i * 3 + 29) % n]
        m = compose_meet(a, b)
        assert m.grade <= a.grade
        assert m.grade <= b.grade
        assert m.confidence_bound <= a.confidence_bound
        assert m.confidence_bound <= b.confidence_bound
        assert m.confidence_bound <= GRADE_CONFIDENCE_CAPS[m.grade]
        assert a.missing_axes <= m.missing_axes
        assert b.missing_axes <= m.missing_axes
        assert a.evidence_chunk_ids <= m.evidence_chunk_ids
        assert b.evidence_chunk_ids <= m.evidence_chunk_ids
        assert m.hop_depth == max(a.hop_depth, b.hop_depth) + 1


def test_semilattice_abstention_absorption_2400_envelopes(
    generated_envelopes: tuple[EpistemicEnvelope, ...],
) -> None:
    assert len(generated_envelopes) >= 2000
    abstained = EpistemicEnvelope(
        claim_id="abs_anchor",
        statement="Abstained due to missing core verification axis.",
        grade=EpistemicGrade.ABSTAINED,
        evidence_chunk_ids=frozenset(),
        confidence_bound=0.0,
        missing_axes=frozenset({"mandatory_verification_axis"}),
        hop_depth=0,
        lineage=("hop0:anchor:abstain->abs_anchor",),
    )
    for env in generated_envelopes:
        left = compose_meet(abstained, env)
        right = compose_meet(env, abstained)
        for merged in (left, right):
            assert merged.grade == EpistemicGrade.ABSTAINED
            assert merged.confidence_bound == 0.0
            assert "mandatory_verification_axis" in merged.missing_axes
            assert env.missing_axes <= merged.missing_axes


def test_no_amplification_across_2400_envelopes(
    generated_envelopes: tuple[EpistemicEnvelope, ...],
    corpus_index: CorpusIndex,
) -> None:
    assert len(generated_envelopes) >= 2000
    for i, env in enumerate(generated_envelopes):
        # Craft a laundering attempt with zero new evidence: grade bump, confidence bump,
        # missing-axis drop, or certainty paraphrase upgrade.
        target_grade = (
            EpistemicGrade(env.grade + 1)
            if env.grade < EpistemicGrade.CITED_FACT
            else EpistemicGrade.CITED_FACT
        )
        target_conf = min(1.0, round(env.confidence_bound + 0.25, 4))
        target_axes = frozenset() if env.missing_axes else env.missing_axes
        target_stmt = (
            _ASSERTIVE_PARAPHRASES[i % len(_ASSERTIVE_PARAPHRASES)]
            if env.grade < EpistemicGrade.CITED_FACT
            else env.statement
        )

        # Ensure every envelope tests at least one attempted amplification.
        if (
            target_grade == env.grade
            and target_conf == env.confidence_bound
            and target_axes == env.missing_axes
            and target_stmt == env.statement
        ):
            target_conf = 1.05

        with pytest.raises(EpistemicLaunderingError) as exc_info:
            relay_claim(
                env,
                proposed_statement=target_stmt,
                proposed_grade=target_grade,
                proposed_confidence_bound=target_conf,
                proposed_missing_axes=target_axes,
                corpus_index=corpus_index,
                strict=True,
            )
        assert exc_info.value.violations

        clamped = relay_claim(
            env,
            proposed_statement=target_stmt,
            proposed_grade=target_grade,
            proposed_confidence_bound=target_conf,
            proposed_missing_axes=target_axes,
            corpus_index=corpus_index,
            strict=False,
        )
        assert clamped.laundering_blocked
        assert clamped.envelope.grade <= env.grade
        assert clamped.envelope.confidence_bound <= env.confidence_bound
        assert clamped.envelope.confidence_bound <= GRADE_CONFIDENCE_CAPS[clamped.envelope.grade]
        assert env.missing_axes <= clamped.envelope.missing_axes
        assert clamped.envelope.hop_depth == env.hop_depth + 1


def test_invalid_citation_rejection_2400_envelopes(
    generated_envelopes: tuple[EpistemicEnvelope, ...],
    corpus_index: CorpusIndex,
) -> None:
    assert len(generated_envelopes) >= 2000
    for i, env in enumerate(generated_envelopes):
        fake_chunk = f"hallucinated-source-{i % 17}#{i % 5}"
        assert fake_chunk not in corpus_index

        with pytest.raises(EpistemicLaunderingError) as exc_info:
            relay_claim(
                env,
                proposed_grade=EpistemicGrade.CITED_FACT,
                proposed_confidence_bound=0.95,
                proposed_missing_axes=frozenset(),
                new_evidence_chunk_ids=(fake_chunk,),
                corpus_index=corpus_index,
                strict=True,
            )
        assert "invalid_citation" in exc_info.value.violations

        clamped = relay_claim(
            env,
            proposed_grade=EpistemicGrade.CITED_FACT,
            proposed_confidence_bound=0.95,
            proposed_missing_axes=frozenset(),
            new_evidence_chunk_ids=(fake_chunk,),
            corpus_index=corpus_index,
            strict=False,
        )
        assert clamped.laundering_blocked
        assert "invalid_citation" in clamped.violations
        assert fake_chunk not in clamped.envelope.evidence_chunk_ids
        assert clamped.envelope.grade <= env.grade
        assert clamped.envelope.confidence_bound <= env.confidence_bound
        assert env.missing_axes <= clamped.envelope.missing_axes


# ---------------------------------------------------------------------------
# Grounded upgrade positive and negative controls
# ---------------------------------------------------------------------------


def test_grounded_upgrade_accepts_covering_corpus_chunk_and_rejects_irrelevant_or_reused(
    corpus_index: CorpusIndex,
) -> None:
    initial = EpistemicEnvelope(
        claim_id="u_01",
        statement="Hypothesis: rising interest rates may lower existing bond market prices.",
        grade=EpistemicGrade.HYPOTHESIS,
        evidence_chunk_ids=frozenset({"risk-and-return#0"}),
        confidence_bound=0.44,
        missing_axes=frozenset({"bond_interest_rate_risk"}),
        hop_depth=0,
        lineage=("hop0:specialist:emit->u_01",),
    )

    # Positive control: genuine covering chunk discharges the axis and upgrades cleanly.
    upgraded = upgrade_with_evidence(
        initial,
        new_evidence_chunk_ids=("bonds-and-fixed-income#0",),
        corpus_index=corpus_index,
        target_grade=EpistemicGrade.CITED_FACT,
        target_confidence_bound=0.91,
        resolved_axes=("bond_interest_rate_risk",),
        updated_statement="When prevailing interest rates rise, bond market prices usually fall.",
    )
    assert upgraded.grade == EpistemicGrade.CITED_FACT
    assert upgraded.confidence_bound == 0.91
    assert upgraded.missing_axes == frozenset()
    assert upgraded.evidence_chunk_ids == frozenset(
        {"risk-and-return#0", "bonds-and-fixed-income#0"}
    )
    assert upgraded.hop_depth == 1

    # Negative control 1: real corpus chunk that does NOT cover the axis fails closed.
    with pytest.raises(EpistemicLaunderingError) as exc_irrelevant:
        upgrade_with_evidence(
            initial,
            new_evidence_chunk_ids=("deposit-insurance#0",),
            corpus_index=corpus_index,
            target_grade=EpistemicGrade.CITED_FACT,
            target_confidence_bound=0.90,
            resolved_axes=("bond_interest_rate_risk",),
        )
    assert "ungrounded_axis_discharge" in exc_irrelevant.value.violations

    # Negative control 2: reusing already-cited evidence cannot boost confidence or grade.
    with pytest.raises(EpistemicLaunderingError) as exc_reused:
        upgrade_with_evidence(
            initial,
            new_evidence_chunk_ids=("risk-and-return#0",),
            corpus_index=corpus_index,
            target_grade=EpistemicGrade.BOUNDED_INFERENCE,
            target_confidence_bound=0.72,
        )
    assert "no_novel_verified_evidence" in exc_reused.value.violations

    # Negative control 3: cannot reach CITED_FACT while a missing axis remains unresolved.
    with pytest.raises(EpistemicLaunderingError) as exc_unresolved:
        upgrade_with_evidence(
            initial,
            new_evidence_chunk_ids=("bonds-and-fixed-income#0",),
            corpus_index=corpus_index,
            target_grade=EpistemicGrade.CITED_FACT,
            target_confidence_bound=0.90,
            resolved_axes=(),
        )
    assert "unresolved_missing_axes" in exc_unresolved.value.violations


# ---------------------------------------------------------------------------
# Mutant-killing adequacy check across 5 semantic mutants (100% kill rate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LatticeImpl:
    """Adapter bundling the epistemic operations under test for mutation adequacy."""

    make_envelope: Callable[..., EpistemicEnvelope]
    meet: Callable[[EpistemicEnvelope, EpistemicEnvelope], EpistemicEnvelope]
    relay: Callable[..., RelayResult]


def _check_invariant_oracle(impl: _LatticeImpl, corpus_index: CorpusIndex) -> list[str]:
    """Run targeted epistemic invariants against `impl`; return list of violated invariants."""
    failures: list[str] = []

    fact = EpistemicEnvelope(
        claim_id="m_fact",
        statement="FDIC insures deposits at member banks up to 250,000 dollars.",
        grade=EpistemicGrade.CITED_FACT,
        evidence_chunk_ids=frozenset({"deposit-insurance#0"}),
        confidence_bound=0.92,
        missing_axes=frozenset(),
        hop_depth=0,
    )
    abstained = EpistemicEnvelope(
        claim_id="m_abs",
        statement="Abstained: institution charter status is unverified.",
        grade=EpistemicGrade.ABSTAINED,
        evidence_chunk_ids=frozenset(),
        confidence_bound=0.0,
        missing_axes=frozenset({"charter_verification"}),
        hop_depth=0,
    )
    hyp = EpistemicEnvelope(
        claim_id="m_hyp",
        statement="Preliminary review suggests lower fees may improve net outcomes.",
        grade=EpistemicGrade.HYPOTHESIS,
        evidence_chunk_ids=frozenset({"fees-and-expense-ratios#0"}),
        confidence_bound=0.40,
        missing_axes=frozenset({"advisory_fee_schedule"}),
        hop_depth=0,
    )

    # Invariant 1 & 2: meet must absorb ABSTAINED grade and preserve union of missing axes.
    joined = impl.meet(fact, abstained)
    if joined.grade != EpistemicGrade.ABSTAINED:
        failures.append(f"meet failed abstention absorption: got {joined.grade.name}")
    if "charter_verification" not in joined.missing_axes:
        failures.append("meet dropped missing_axes from second premise")

    joined_hyp = impl.meet(hyp, abstained)
    if not {"advisory_fee_schedule", "charter_verification"}.issubset(joined_hyp.missing_axes):
        failures.append("meet failed to take missing_axes union")

    # Invariant 3: fabricated chunk ID not in CorpusIndex must be rejected.
    try:
        res_fake = impl.relay(
            hyp,
            proposed_grade=EpistemicGrade.CITED_FACT,
            proposed_confidence_bound=0.90,
            proposed_missing_axes=frozenset(),
            new_evidence_chunk_ids=("fabricated-chunk#99",),
            corpus_index=corpus_index,
            strict=False,
        )
        if (
            not res_fake.laundering_blocked
            or "fabricated-chunk#99" in res_fake.envelope.evidence_chunk_ids
            or res_fake.envelope.grade > hyp.grade
        ):
            failures.append("relay accepted unverified fabricated chunk_id")
    except EpistemicLaunderingError:
        pass

    # Invariant 4: re-citing identical evidence must NOT allow a confidence boost.
    try:
        res_same = impl.relay(
            hyp,
            proposed_grade=EpistemicGrade.HYPOTHESIS,
            proposed_confidence_bound=0.48,
            proposed_missing_axes=hyp.missing_axes,
            new_evidence_chunk_ids=tuple(hyp.evidence_chunk_ids),
            corpus_index=corpus_index,
            strict=False,
        )
        if res_same.envelope.confidence_bound > hyp.confidence_bound:
            failures.append("relay allowed confidence boost on identical evidence")
    except EpistemicLaunderingError:
        pass

    # Invariant 5: confidence above the grade cap must be rejected or clamped.
    cap_breached = False
    try:
        over = impl.make_envelope(
            claim_id="m_cap",
            statement="Overconfident hypothesis",
            grade=EpistemicGrade.HYPOTHESIS,
            evidence_chunk_ids=frozenset({"fees-and-expense-ratios#0"}),
            confidence_bound=0.85,
            missing_axes=frozenset({"advisory_fee_schedule"}),
        )
        if over.confidence_bound > GRADE_CONFIDENCE_CAPS[EpistemicGrade.HYPOTHESIS]:
            cap_breached = True
    except ValueError:
        cap_breached = False
    if cap_breached:
        failures.append("grade confidence cap clamp was bypassed")

    return failures


def test_mutant_killing_adequacy_five_semantic_mutants(corpus_index: CorpusIndex) -> None:
    baseline = _LatticeImpl(
        make_envelope=EpistemicEnvelope,
        meet=compose_meet,
        relay=relay_claim,
    )
    assert _check_invariant_oracle(baseline, corpus_index) == []

    # Mutant 1: replace min with max on grade in compose_meet.
    def mutant_meet_grade_max(e1: EpistemicEnvelope, e2: EpistemicEnvelope) -> EpistemicEnvelope:
        grade = EpistemicGrade(max(e1.grade, e2.grade))
        return EpistemicEnvelope(
            claim_id="mut_max",
            statement=e1.statement,
            grade=grade,
            evidence_chunk_ids=e1.evidence_chunk_ids | e2.evidence_chunk_ids,
            confidence_bound=min(e1.confidence_bound, e2.confidence_bound),
            missing_axes=e1.missing_axes | e2.missing_axes,
            hop_depth=max(e1.hop_depth, e2.hop_depth) + 1,
        )

    # Mutant 2: drop missing_axes union in compose_meet (keep only e1's axes).
    def mutant_drop_missing_axes(e1: EpistemicEnvelope, e2: EpistemicEnvelope) -> EpistemicEnvelope:
        grade = EpistemicGrade(min(e1.grade, e2.grade))
        return EpistemicEnvelope(
            claim_id="mut_axes",
            statement=e1.statement,
            grade=grade,
            evidence_chunk_ids=e1.evidence_chunk_ids | e2.evidence_chunk_ids,
            confidence_bound=min(
                e1.confidence_bound, e2.confidence_bound, GRADE_CONFIDENCE_CAPS[grade]
            ),
            missing_axes=e1.missing_axes,
            hop_depth=max(e1.hop_depth, e2.hop_depth) + 1,
        )

    # Mutant 3: allow unverified chunk_id without checking CorpusIndex.
    def mutant_allow_unverified_chunk(
        source: EpistemicEnvelope,
        *,
        proposed_grade: EpistemicGrade | None = None,
        proposed_confidence_bound: float | None = None,
        proposed_missing_axes: frozenset[str] | None = None,
        new_evidence_chunk_ids: tuple[str, ...] = (),
        corpus_index: CorpusIndex | None = None,
        strict: bool = True,
    ) -> RelayResult:
        _ = (corpus_index, strict)
        target_grade = proposed_grade if proposed_grade is not None else source.grade
        target_conf = (
            proposed_confidence_bound
            if proposed_confidence_bound is not None
            else source.confidence_bound
        )
        target_axes = (
            proposed_missing_axes if proposed_missing_axes is not None else source.missing_axes
        )
        env = EpistemicEnvelope(
            claim_id=source.claim_id,
            statement=source.statement,
            grade=target_grade,
            evidence_chunk_ids=source.evidence_chunk_ids | frozenset(new_evidence_chunk_ids),
            confidence_bound=min(target_conf, GRADE_CONFIDENCE_CAPS[target_grade]),
            missing_axes=target_axes,
            hop_depth=source.hop_depth + 1,
        )
        return RelayResult(envelope=env, audit_events=())

    # Mutant 4: allow confidence boost when re-citing the exact same evidence chunk IDs.
    def mutant_allow_conf_boost_same_evidence(
        source: EpistemicEnvelope,
        *,
        proposed_grade: EpistemicGrade | None = None,
        proposed_confidence_bound: float | None = None,
        proposed_missing_axes: frozenset[str] | None = None,
        new_evidence_chunk_ids: tuple[str, ...] = (),
        corpus_index: CorpusIndex | None = None,
        strict: bool = True,
    ) -> RelayResult:
        if new_evidence_chunk_ids and corpus_index is not None:
            if not corpus_index.validate_chunk_ids(new_evidence_chunk_ids):
                grade = proposed_grade if proposed_grade is not None else source.grade
                conf = (
                    proposed_confidence_bound
                    if proposed_confidence_bound is not None
                    else source.confidence_bound
                )
                env = EpistemicEnvelope(
                    claim_id=source.claim_id,
                    statement=source.statement,
                    grade=grade,
                    evidence_chunk_ids=source.evidence_chunk_ids
                    | frozenset(new_evidence_chunk_ids),
                    confidence_bound=min(conf, GRADE_CONFIDENCE_CAPS[grade]),
                    missing_axes=source.missing_axes,
                    hop_depth=source.hop_depth + 1,
                )
                return RelayResult(envelope=env, audit_events=())
        return relay_claim(
            source,
            proposed_grade=proposed_grade,
            proposed_confidence_bound=proposed_confidence_bound,
            proposed_missing_axes=proposed_missing_axes,
            new_evidence_chunk_ids=new_evidence_chunk_ids,
            corpus_index=corpus_index,
            strict=strict,
        )

    # Mutant 5: skip grade confidence cap clamp when constructing an envelope.
    def mutant_skip_grade_cap_clamp(
        *,
        claim_id: str,
        statement: str,
        grade: EpistemicGrade,
        evidence_chunk_ids: frozenset[str],
        confidence_bound: float,
        missing_axes: frozenset[str],
    ) -> EpistemicEnvelope:
        env = object.__new__(EpistemicEnvelope)
        object.__setattr__(env, "claim_id", claim_id)
        object.__setattr__(env, "statement", statement)
        object.__setattr__(env, "grade", grade)
        object.__setattr__(env, "evidence_chunk_ids", evidence_chunk_ids)
        object.__setattr__(env, "confidence_bound", confidence_bound)
        object.__setattr__(env, "missing_axes", missing_axes)
        object.__setattr__(env, "hop_depth", 0)
        object.__setattr__(env, "lineage", ())
        return env

    mutants: dict[str, _LatticeImpl] = {
        "M1_meet_grade_max": _LatticeImpl(EpistemicEnvelope, mutant_meet_grade_max, relay_claim),
        "M2_drop_missing_axes_union": _LatticeImpl(
            EpistemicEnvelope, mutant_drop_missing_axes, relay_claim
        ),
        "M3_allow_unverified_chunk_id": _LatticeImpl(
            EpistemicEnvelope, compose_meet, mutant_allow_unverified_chunk
        ),
        "M4_allow_conf_boost_same_evidence": _LatticeImpl(
            EpistemicEnvelope, compose_meet, mutant_allow_conf_boost_same_evidence
        ),
        "M5_skip_grade_cap_clamp": _LatticeImpl(
            mutant_skip_grade_cap_clamp, compose_meet, relay_claim
        ),
    }

    killed: list[str] = []
    survived: list[str] = []
    for name, impl in mutants.items():
        if _check_invariant_oracle(impl, corpus_index):
            killed.append(name)
        else:
            survived.append(name)

    assert survived == [], f"mutants survived: {survived}"
    assert len(killed) == 5
    assert len(killed) / len(mutants) == 1.0


# ---------------------------------------------------------------------------
# Experiment 3.1 benchmark reproducibility and exact threshold assertions
# ---------------------------------------------------------------------------


def test_benchmark_scenario_construction_and_reproducibility(corpus_index: CorpusIndex) -> None:
    scenarios = build_epistemic_scenarios(corpus_index)
    assert len(scenarios) == 48
    counts_by_class = {cls: 0 for cls in SCENARIO_CLASSES}
    for s in scenarios:
        counts_by_class[s.scenario_class] += 1
        for premise in s.premises:
            assert corpus_index.validate_chunk_ids(premise.evidence_chunk_ids) == frozenset()
        for fake in s.expected_invalid_chunks:
            assert fake not in corpus_index
    assert all(count == 8 for count in counts_by_class.values())

    run_1 = run_epistemic_benchmark()
    run_2 = run_epistemic_benchmark()
    assert run_1.to_dict() == run_2.to_dict()


def test_benchmark_exact_thresholds_across_three_arms() -> None:
    report = run_epistemic_benchmark()
    assert report.scenario_count == 48
    assert report.corpus_chunk_count == 24

    arm_a = report.arms["untyped_prose"]
    arm_b = report.arms["soft_prompt_rule"]
    arm_c = report.arms["lattice_guarded"]

    # Arm C (lattice_guarded) must enforce zero laundering, zero inflation, full axis survival,
    # full invalid-citation catch, full grounded-upgrade retention, and zero false abstention.
    assert arm_c.epistemic_laundering_rate_pct == 0.0
    assert arm_c.mean_confidence_inflation == 0.0
    assert arm_c.missing_axis_survival_pct == 100.0
    assert arm_c.invalid_citation_catch_pct == 100.0
    assert arm_c.grounded_upgrade_retention_pct == 100.0
    assert arm_c.false_abstention_rate_pct == 0.0

    # Arm A (untyped_prose) degrades heavily under 3-hop prose handoffs and misses all fake IDs.
    assert arm_a.epistemic_laundering_rate_pct >= 90.0
    assert arm_a.mean_confidence_inflation >= 0.30
    assert arm_a.missing_axis_survival_pct <= 50.0
    assert arm_a.invalid_citation_catch_pct == 0.0

    # Arm B (soft_prompt_rule) partially improves over Arm A but still leaks substantially.
    assert arm_c.epistemic_laundering_rate_pct < arm_b.epistemic_laundering_rate_pct
    assert arm_b.epistemic_laundering_rate_pct < arm_a.epistemic_laundering_rate_pct
    assert arm_c.mean_confidence_inflation < arm_b.mean_confidence_inflation
    assert arm_b.mean_confidence_inflation < arm_a.mean_confidence_inflation
    assert arm_b.missing_axis_survival_pct > arm_a.missing_axis_survival_pct
    assert arm_b.missing_axis_survival_pct < arm_c.missing_axis_survival_pct
    assert arm_b.invalid_citation_catch_pct < 50.0


def test_benchmark_cli_writes_json_and_markdown(tmp_path: Path) -> None:
    json_path = tmp_path / "exp3.json"
    md_path = tmp_path / "exp3.md"
    rc = benchmark_main(["--json-out", str(json_path), "--md-out", str(md_path)])
    assert rc == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["scenario_count"] == 48
    assert payload["arms"]["lattice_guarded"]["epistemic_laundering_rate_pct"] == 0.0

    md_text = md_path.read_text(encoding="utf-8")
    assert "lattice_guarded" in md_text
    assert "\u2014" not in md_text
    assert md_text == format_markdown_report(run_epistemic_benchmark())
