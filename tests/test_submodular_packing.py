"""Tests for budgeted monotone submodular context packing and prefix-cache stability.

Covers:
- Pure-stdlib compliance of `ballast.core.submodular` (stdlib + existing `ballast.core` only).
- 500 randomized subset pairs asserting exact monotonicity and diminishing returns (0 violations).
- Hard knapsack token-budget theorem across randomized budgets and oversized chunks.
- Exact equivalence between CELF lazy greedy and naive unaccelerated greedy.
- Brute-force optimum comparison over 50 randomized small pools (|V| = 10, mean ratio >= 0.95).
- Order invariance of F(S) under `stabilize_prefix_order` and arbitrary permutations.
- Prefix-cache retention sanity and 5 semantic mutant-killing checks (100% kill rate).
- `SubmodularRetriever` compliance with `RetrieverLike` protocol and stateful multi-turn usage.
- Deterministic 36-scenario 3-turn benchmark over all 24 real `corpus/*.md` documents.
"""

from __future__ import annotations

import ast
import json
import random
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from ballast.core.chunk import Chunk, chunk_document
from ballast.core.corpus import load_corpus
from ballast.core.retrieve import RetrieverLike
from ballast.core.submodular import (
    PackingResult,
    QueryAspect,
    SubmodularObjective,
    SubmodularRetriever,
    canonical_chunk_key,
    decompose_query_aspects,
    estimate_tokens,
    pack_submodular_knapsack,
    prefix_cache_metrics,
    stabilize_prefix_order,
)
from ballast.eval.submodular_benchmark import (
    BUDGETS,
    CHUNK_MAX_WORDS,
    CHUNK_OVERLAP_WORDS,
    DEFAULT_CORPUS_DIR,
    STRATEGY_NAMES,
    CorpusBM25Retriever,
    build_query_families,
    build_scenarios,
    run_submodular_benchmark,
)
from ballast.eval.submodular_benchmark import (
    main as benchmark_main,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def corpus_chunks() -> tuple[Chunk, ...]:
    docs = load_corpus(DEFAULT_CORPUS_DIR)
    chunks = [
        chunk
        for doc in docs
        for chunk in chunk_document(
            doc, max_tokens=CHUNK_MAX_WORDS, overlap_tokens=CHUNK_OVERLAP_WORDS
        )
    ]
    return tuple(chunks)


@pytest.fixture(scope="module")
def corpus_retriever(corpus_chunks: tuple[Chunk, ...]) -> CorpusBM25Retriever:
    return CorpusBM25Retriever(corpus_chunks)


# ---------------------------------------------------------------------------
# Pure-stdlib compliance & token cost estimator
# ---------------------------------------------------------------------------


def test_submodular_module_uses_only_stdlib_and_ballast_core() -> None:
    module_path = REPO_ROOT / "src" / "ballast" / "core" / "submodular.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    allowed = sys.stdlib_module_names | {"ballast"}
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    disallowed = imported_roots - allowed
    assert disallowed == set(), f"unexpected third-party imports: {sorted(disallowed)}"


def test_estimate_tokens_is_deterministic_positive_and_monotonic() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("   \n\t  ") == 1
    short = estimate_tokens("index fund fees")
    long_text = estimate_tokens(
        "index fund fees compound over decades and reduce net portfolio returns"
    )
    assert isinstance(short, int) and short >= 1
    assert long_text > short
    assert estimate_tokens("diversification") == estimate_tokens("diversification")


def test_decompose_query_aspects_handles_explicit_clauses_and_single_query() -> None:
    explicit = decompose_query_aspects(
        "",
        aspects=[
            QueryAspect(name="a1", terms=frozenset({"bond", "duration"}), weight=2.0),
            QueryAspect(name="a2", terms=frozenset({"inflation", "cpi"}), weight=1.0),
        ],
    )
    assert len(explicit) == 2
    assert abs(sum(a.weight for a in explicit) - 1.0) < 1e-12
    assert abs(explicit[0].weight - (2.0 / 3.0)) < 1e-12

    clauses = decompose_query_aspects("emergency fund cash; FDIC deposit insurance; Roth IRA")
    assert len(clauses) == 3

    single = decompose_query_aspects("How do expense ratios affect index fund returns?")
    assert len(single) >= 4
    assert abs(sum(a.weight for a in single) - 1.0) < 1e-12

    fallback = decompose_query_aspects("   ")
    assert len(fallback) == 1 and fallback[0].weight == 1.0


# ---------------------------------------------------------------------------
# 500 randomized subset pairs: exact monotonicity & diminishing returns
# ---------------------------------------------------------------------------


def test_submodular_monotonicity_and_diminishing_returns_500_pairs(
    corpus_chunks: tuple[Chunk, ...],
) -> None:
    rng = random.Random(20260901)
    sample_chunks = corpus_chunks[:30]
    texts = {c.chunk_id: f"{c.title} {c.heading_path} {c.text}" for c in sample_chunks}
    aspects = (
        "asset allocation rebalancing stocks bonds",
        "FDIC deposit insurance coverage bank safety",
        "survivorship bias out-of-sample backtest trading costs",
        "expense ratio passive index fund compounding",
    )
    objective = SubmodularObjective(texts, aspects=aspects, diversity_weight=0.25)
    pool_ids = list(objective.candidate_ids)

    assert objective.evaluate(()) == 0.0

    monotonicity_violations = 0
    submodularity_violations = 0
    exact_marginal_violations = 0

    for _ in range(500):
        t_size = rng.randint(1, len(pool_ids) - 1)
        t_list = rng.sample(pool_ids, t_size)
        s_size = rng.randint(0, t_size)
        s_list = rng.sample(t_list, s_size)
        t_set = frozenset(t_list)
        s_set = frozenset(s_list)
        remaining = [cid for cid in pool_ids if cid not in t_set]
        e = rng.choice(remaining)

        f_s = objective.evaluate(s_set)
        f_se = objective.evaluate(s_set | {e})
        f_t = objective.evaluate(t_set)
        f_te = objective.evaluate(t_set | {e})

        gain_s_eval = f_se - f_s
        gain_t_eval = f_te - f_t
        gain_s_exact = objective.marginal_gain(s_set, e)
        gain_t_exact = objective.marginal_gain(t_set, e)

        if f_se + 1e-12 < f_s or gain_s_exact < 0.0:
            monotonicity_violations += 1
        if gain_s_eval + 1e-12 < gain_t_eval or gain_s_exact < gain_t_exact:
            submodularity_violations += 1
        if abs(gain_s_eval - gain_s_exact) > 1e-12 or abs(gain_t_eval - gain_t_exact) > 1e-12:
            exact_marginal_violations += 1

    assert monotonicity_violations == 0
    assert submodularity_violations == 0
    assert exact_marginal_violations == 0


# ---------------------------------------------------------------------------
# Knapsack hard-budget theorem & CELF exact equivalence to naive greedy
# ---------------------------------------------------------------------------


def _naive_greedy_branch(
    objective: SubmodularObjective,
    costs: Mapping[str, int],
    budget_tokens: int,
    *,
    by_density: bool,
) -> tuple[tuple[str, ...], float]:
    remaining = budget_tokens
    selected: list[str] = []
    unselected = [cid for cid in objective.candidate_ids if costs[cid] <= budget_tokens]
    while unselected:
        best_cid: str | None = None
        best_key: tuple[float, str] | None = None
        for cid in list(unselected):
            cost = costs[cid]
            if cost > remaining:
                unselected.remove(cid)
                continue
            gain = objective.marginal_gain(selected, cid)
            if gain <= 0.0:
                unselected.remove(cid)
                continue
            prio = (gain / cost) if by_density else gain
            cand_key = (-prio, cid)
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_cid = cid
        if best_cid is None:
            break
        selected.append(best_cid)
        remaining -= costs[best_cid]
        unselected.remove(best_cid)
    selected_tuple = tuple(selected)
    return selected_tuple, objective.evaluate(selected_tuple)


def test_knapsack_hard_budget_theorem_across_100_randomized_trials(
    corpus_chunks: tuple[Chunk, ...],
) -> None:
    rng = random.Random(20260902)
    sample_chunks = corpus_chunks[:24]
    texts = {c.chunk_id: f"{c.title} {c.text}" for c in sample_chunks}
    objective = SubmodularObjective(
        texts,
        aspects=(
            "emergency fund liquid cash",
            "bonds interest rate duration",
            "index fund expense ratio",
        ),
    )

    for trial in range(100):
        costs = {cid: rng.randint(15, 220) for cid in objective.candidate_ids}
        # Inject oversized chunks on every trial.
        oversized_id = objective.candidate_ids[trial % len(objective.candidate_ids)]
        budget = 0 if trial == 0 else (10 if trial == 1 else rng.randint(40, 700))
        costs[oversized_id] = budget + rng.randint(1, 300)

        result = pack_submodular_knapsack(objective, costs, budget)
        actual_cost = sum(costs[cid] for cid in result.selected_ids)
        assert actual_cost == result.tokens_used
        assert result.tokens_used <= budget
        assert oversized_id not in result.selected_ids
        assert len(result.selected_ids) == len(set(result.selected_ids))


def test_celf_matches_naive_greedy_identically_with_fewer_evaluations(
    corpus_chunks: tuple[Chunk, ...],
) -> None:
    rng = random.Random(20260903)
    sample_chunks = corpus_chunks[:25]
    texts = {c.chunk_id: f"{c.title} {c.text}" for c in sample_chunks}
    objective = SubmodularObjective(
        texts,
        aspects=(
            "rebalancing asset allocation",
            "inflation purchasing power TIPS",
            "credit card APR debt",
            "backtest survivorship bias",
        ),
    )

    total_celf = 0
    total_naive = 0
    for _ in range(20):
        costs = {cid: rng.randint(40, 140) for cid in objective.candidate_ids}
        budget = rng.randint(250, 650)

        result = pack_submodular_knapsack(objective, costs, budget)
        unit_ids, unit_val = _naive_greedy_branch(objective, costs, budget, by_density=False)
        dens_ids, dens_val = _naive_greedy_branch(objective, costs, budget, by_density=True)
        expected_opt = max(unit_val, dens_val)

        assert abs(result.unit_objective_value - unit_val) < 1e-12
        assert abs(result.density_objective_value - dens_val) < 1e-12
        assert abs(result.objective_value - expected_opt) < 1e-12
        assert result.selected_ids in (unit_ids, dens_ids)
        assert result.celf_evaluations <= result.naive_evaluations
        total_celf += result.celf_evaluations
        total_naive += result.naive_evaluations

    assert total_celf < total_naive


# ---------------------------------------------------------------------------
# Brute-force optimum comparison over 50 randomized small pools (|V| = 10)
# ---------------------------------------------------------------------------


def test_brute_force_optimum_comparison_50_small_pools(
    corpus_chunks: tuple[Chunk, ...],
) -> None:
    rng = random.Random(20260904)
    aspect_bank = (
        "asset allocation rebalancing stocks bonds",
        "FDIC deposit insurance bank savings",
        "expense ratio index fund compounding",
        "inflation purchasing power TIPS treasury",
        "backtest survivorship bias out-of-sample",
        "emergency fund liquid cash credit card debt",
    )
    theoretical_floor = 0.5 * (1.0 - (1.0 / 2.718281828459045))
    ratios: list[float] = []

    for _ in range(50):
        pool = rng.sample(list(corpus_chunks), 10)
        texts = {c.chunk_id: f"{c.title} {c.text}" for c in pool}
        chosen_aspects = rng.sample(aspect_bank, 3)
        objective = SubmodularObjective(texts, aspects=chosen_aspects, diversity_weight=0.25)
        ids = objective.candidate_ids
        costs = {cid: rng.randint(35, 130) for cid in ids}
        budget = rng.randint(150, 420)

        celf = pack_submodular_knapsack(objective, costs, budget)

        # Exact brute-force optimum over all 2^10 = 1024 subsets.
        best_opt = 0.0
        for mask in range(1, 1 << len(ids)):
            subset = [ids[bit] for bit in range(len(ids)) if (mask >> bit) & 1]
            if sum(costs[cid] for cid in subset) > budget:
                continue
            val = objective.evaluate(subset)
            if val > best_opt:
                best_opt = val

        if best_opt > 0.0:
            ratio = celf.objective_value / best_opt
            assert ratio >= theoretical_floor
            ratios.append(ratio)

    assert len(ratios) == 50
    mean_ratio = sum(ratios) / len(ratios)
    assert mean_ratio >= 0.95, f"expected mean approximation ratio >= 0.95, got {mean_ratio:.4f}"


# ---------------------------------------------------------------------------
# Order invariance & prefix-cache stability tests
# ---------------------------------------------------------------------------


def test_objective_is_order_invariant_under_stabilize_prefix_order(
    corpus_chunks: tuple[Chunk, ...],
) -> None:
    rng = random.Random(20260905)
    pool = corpus_chunks[:15]
    texts = {c.chunk_id: f"{c.title} {c.text}" for c in pool}
    objective = SubmodularObjective(texts, query="diversification rebalancing bonds inflation")
    selected = [c.chunk_id for c in pool[:6]]
    prior = [selected[4], selected[1], "unrelated#0", selected[0]]

    base_val = objective.evaluate(selected)
    stabilized = stabilize_prefix_order(selected, prior)
    assert set(stabilized) == set(selected)
    assert objective.evaluate(stabilized) == base_val

    for _ in range(25):
        perm = list(selected)
        rng.shuffle(perm)
        assert objective.evaluate(perm) == base_val


def test_stabilize_prefix_order_and_prefix_cache_metrics_sanity() -> None:
    costs = {
        "alpha#0": 80,
        "beta#2": 90,
        "beta#10": 70,
        "gamma#1": 100,
        "delta#0": 60,
    }

    # Turn 1 with no prior: canonical (source_stem, numeric chunk_index) order.
    t1 = stabilize_prefix_order(["beta#10", "gamma#1", "beta#2"], ())
    assert t1 == ("beta#2", "beta#10", "gamma#1")
    assert canonical_chunk_key("beta#2") < canonical_chunk_key("beta#10")

    # Turn 2 monotonic expansion: 100% of overlapping tokens preserved in exact leading prefix.
    t2 = stabilize_prefix_order(["alpha#0", "beta#10", "gamma#1", "beta#2"], t1)
    assert t2 == ("beta#2", "beta#10", "gamma#1", "alpha#0")
    pm_expand = prefix_cache_metrics(t1, t2, costs)
    assert pm_expand.leading_prefix_chunks == 3
    assert pm_expand.retention_of_overlap_pct == 100.0

    # Turn 3 with tail drop + new chunk: retained leading prefix stays intact.
    t3 = stabilize_prefix_order(["beta#2", "beta#10", "delta#0"], t2)
    assert t3 == ("beta#2", "beta#10", "delta#0")
    pm_tail = prefix_cache_metrics(t2, t3, costs)
    assert pm_tail.leading_prefix_chunks == 2
    assert pm_tail.retention_of_overlap_pct == 100.0

    # Priority ordering places anchor chunks first while keeping retained chunks strictly first.
    t_prio = stabilize_prefix_order(
        ["alpha#0", "delta#0", "gamma#1"],
        ("gamma#1",),
        new_chunk_priority=("delta#0", "alpha#0"),
    )
    assert t_prio == ("gamma#1", "delta#0", "alpha#0")


# ---------------------------------------------------------------------------
# Mutant-killing adequacy across 5 semantic mutants (100% kill rate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PackerImpl:
    pack: Callable[[SubmodularObjective, Mapping[str, int], int], PackingResult]
    order: Callable[[Iterable[str], Sequence[str]], tuple[str, ...]]
    evaluate_cov: Callable[[SubmodularObjective, Iterable[str]], float]


def _check_packer_oracle(impl: _PackerImpl) -> list[str]:
    failures: list[str] = []

    # Case 1: Density branch is essential (1 big item covers 2 aspects -> higher unit gain than
    # any single small item, so unit-only picks big#0 and exhausts the budget; density picks all
    # 3 small items covering all 3 aspects for strictly higher total objective).
    texts_density = {
        "big#0": "alpha alpha beta beta overview",
        "s1#0": "alpha alpha alpha",
        "s2#0": "beta beta beta",
        "s3#0": "gamma gamma gamma",
    }
    obj_density = SubmodularObjective(
        texts_density,
        aspects=("alpha", "beta", "gamma"),
        diversity_weight=0.0,
    )
    costs_density = {"big#0": 100, "s1#0": 33, "s2#0": 33, "s3#0": 33}
    res_density = impl.pack(obj_density, costs_density, 100)
    if set(res_density.selected_ids) != {"s1#0", "s2#0", "s3#0"}:
        failures.append(f"failed density-dominated instance: picked {res_density.selected_ids}")

    # Case 2: Unit-cost branch is essential (Krause-Guestrin adversarial trap).
    # tiny#0 has very high gain/cost ratio (cost=5) but eats budget so big_core#0 (cost=98) fails.
    texts_unit = {
        "tiny#0": "alpha",
        "big_core#0": "alpha beta gamma delta epsilon zeta eta theta",
    }
    obj_unit = SubmodularObjective(
        texts_unit,
        aspects=("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"),
        diversity_weight=0.0,
    )
    costs_unit = {"tiny#0": 5, "big_core#0": 98}
    res_unit = impl.pack(obj_unit, costs_unit, 100)
    if res_unit.selected_ids != ("big_core#0",):
        failures.append(f"failed unit-cost trap instance: picked {res_unit.selected_ids}")

    # Case 3: Diminishing returns check (adding duplicate chunk must yield strictly smaller gain).
    texts_dr = {
        "dup1#0": "bond duration rate sensitivity",
        "dup2#0": "bond duration rate sensitivity",
        "other#0": "inflation cpi purchasing power",
    }
    obj_dr = SubmodularObjective(
        texts_dr,
        aspects=("bond duration rate", "inflation cpi purchasing"),
        diversity_weight=0.0,
    )
    gain_first = impl.evaluate_cov(obj_dr, ("dup1#0",)) - impl.evaluate_cov(obj_dr, ())
    gain_second = impl.evaluate_cov(obj_dr, ("dup1#0", "dup2#0")) - impl.evaluate_cov(
        obj_dr, ("dup1#0",)
    )
    if not (gain_second < gain_first - 1e-6):
        failures.append(
            f"failed diminishing returns check: first={gain_first:.4f}, second={gain_second:.4f}"
        )

    # Case 4: Prefix-cache stability must retain exact leading order of prior_prefix_ids.
    prior = ("zeta#0", "beta#1", "alpha#0")
    curr_set = ("alpha#0", "beta#1", "zeta#0", "delta#0")
    ordered = impl.order(curr_set, prior)
    if ordered[:3] != prior:
        failures.append(f"failed prefix retention: expected leading {prior}, got {ordered}")

    return failures


def test_mutant_killing_adequacy_five_semantic_mutants() -> None:
    baseline = _PackerImpl(
        pack=pack_submodular_knapsack,
        order=stabilize_prefix_order,
        evaluate_cov=lambda obj, s: obj.evaluate_components(s)[0],
    )
    assert _check_packer_oracle(baseline) == []

    # Mutant 1: Drop density branch (run unit-cost greedy only).
    def mutant_unit_only(
        obj: SubmodularObjective, costs: Mapping[str, int], budget: int
    ) -> PackingResult:
        ids, val = _naive_greedy_branch(obj, costs, budget, by_density=False)
        cov, div = obj.evaluate_components(ids)
        return PackingResult(
            selected_ids=ids,
            objective_value=val,
            coverage_value=cov,
            diversity_value=div,
            tokens_used=sum(costs[c] for c in ids),
            budget_tokens=budget,
            winning_branch="unit",
            unit_objective_value=val,
            density_objective_value=0.0,
            celf_evaluations=1,
            naive_evaluations=1,
            eval_savings_pct=0.0,
            candidate_pool_size=len(obj.candidate_ids),
            aspect_coverage=obj.aspect_coverage(ids),
        )

    # Mutant 2: Drop unit-cost branch (run density greedy only).
    def mutant_density_only(
        obj: SubmodularObjective, costs: Mapping[str, int], budget: int
    ) -> PackingResult:
        ids, val = _naive_greedy_branch(obj, costs, budget, by_density=True)
        cov, div = obj.evaluate_components(ids)
        return PackingResult(
            selected_ids=ids,
            objective_value=val,
            coverage_value=cov,
            diversity_value=div,
            tokens_used=sum(costs[c] for c in ids),
            budget_tokens=budget,
            winning_branch="density",
            unit_objective_value=0.0,
            density_objective_value=val,
            celf_evaluations=1,
            naive_evaluations=1,
            eval_savings_pct=0.0,
            candidate_pool_size=len(obj.candidate_ids),
            aspect_coverage=obj.aspect_coverage(ids),
        )

    # Mutant 3: Reverse greedy sort order (pick lowest marginal gain first).
    def mutant_reverse_sort(
        obj: SubmodularObjective, costs: Mapping[str, int], budget: int
    ) -> PackingResult:
        ranked = sorted(obj.candidate_ids, key=lambda cid: obj.marginal_gain((), cid))
        selected: list[str] = []
        rem = budget
        for cid in ranked:
            if costs[cid] <= rem:
                selected.append(cid)
                rem -= costs[cid]
        ids = tuple(selected)
        cov, div = obj.evaluate_components(ids)
        return PackingResult(
            selected_ids=ids,
            objective_value=cov + div,
            coverage_value=cov,
            diversity_value=div,
            tokens_used=budget - rem,
            budget_tokens=budget,
            winning_branch="reversed",
            unit_objective_value=cov + div,
            density_objective_value=cov + div,
            celf_evaluations=1,
            naive_evaluations=1,
            eval_savings_pct=0.0,
            candidate_pool_size=len(obj.candidate_ids),
            aspect_coverage=obj.aspect_coverage(ids),
        )

    # Mutant 4: Remove diminishing returns (linear additive sum instead of 1 - prod(1 - p)).
    def mutant_linear_coverage(obj: SubmodularObjective, selected: Iterable[str]) -> float:
        total = 0.0
        for cid in set(selected):
            for a_idx, aspect in enumerate(obj.aspects):
                total += aspect.weight * obj.coverage_probability(cid, a_idx)
        return total

    # Mutant 5: Scramble prefix order (ignore prior_prefix_ids and sort lexicographically).
    def mutant_scramble_prefix(selected: Iterable[str], prior: Sequence[str]) -> tuple[str, ...]:
        _ = prior
        return tuple(sorted(set(selected)))

    mutants: dict[str, _PackerImpl] = {
        "M1_drop_density_branch": _PackerImpl(
            mutant_unit_only, stabilize_prefix_order, baseline.evaluate_cov
        ),
        "M2_drop_unit_branch": _PackerImpl(
            mutant_density_only, stabilize_prefix_order, baseline.evaluate_cov
        ),
        "M3_reverse_sort_order": _PackerImpl(
            mutant_reverse_sort, stabilize_prefix_order, baseline.evaluate_cov
        ),
        "M4_remove_diminishing_returns": _PackerImpl(
            pack_submodular_knapsack, stabilize_prefix_order, mutant_linear_coverage
        ),
        "M5_scramble_prefix_order": _PackerImpl(
            pack_submodular_knapsack, mutant_scramble_prefix, baseline.evaluate_cov
        ),
    }

    killed: list[str] = []
    survived: list[str] = []
    for name, impl in mutants.items():
        if _check_packer_oracle(impl):
            killed.append(name)
        else:
            survived.append(name)

    assert survived == [], f"mutants survived: {survived}"
    assert len(killed) == 5


# ---------------------------------------------------------------------------
# SubmodularRetriever protocol & stateful integration tests
# ---------------------------------------------------------------------------


def test_submodular_retriever_satisfies_protocol_and_tracks_prefix(
    corpus_retriever: CorpusBM25Retriever,
) -> None:
    retriever = SubmodularRetriever(
        base=corpus_retriever,
        budget_tokens=450,
        pool=24,
        stabilize_prefix=True,
        stateful_prefix=True,
    )
    assert isinstance(retriever, RetrieverLike)

    t1 = retriever.retrieve("emergency fund cash reserve; FDIC deposit insurance coverage")
    assert t1
    assert sum(estimate_tokens(item.chunk.text) for item in t1) <= 450
    assert retriever.last_packing is not None
    assert retriever.last_packing.tokens_used <= 450
    t1_ids = tuple(item.chunk.chunk_id for item in t1)
    assert retriever.last_prefix_ids == t1_ids

    t2 = retriever.retrieve(
        "emergency fund cash reserve; FDIC deposit insurance coverage; Roth IRA retirement match"
    )
    assert t2
    assert sum(estimate_tokens(item.chunk.text) for item in t2) <= 450
    t2_ids = tuple(item.chunk.chunk_id for item in t2)

    # All retained chunks from Turn 1 appear strictly before any newly added Turn 2 chunks.
    retained_in_t2 = [cid for cid in t1_ids if cid in set(t2_ids)]
    assert list(t2_ids[: len(retained_in_t2)]) == retained_in_t2

    retriever.reset_prefix()
    assert retriever.last_prefix_ids == ()
    assert retriever.last_packing is None

    # enforce_k caps item count in addition to the hard token budget.
    capped = SubmodularRetriever(
        base=corpus_retriever,
        budget_tokens=800,
        pool=24,
        enforce_k=True,
    )
    assert isinstance(capped, RetrieverLike)
    limited = capped.retrieve("index funds expense ratios diversification", k=2)
    assert 1 <= len(limited) <= 2


# ---------------------------------------------------------------------------
# 36-scenario 3-turn benchmark reproducibility & empirical thresholds
# ---------------------------------------------------------------------------


def test_benchmark_covers_all_24_corpus_docs_and_is_deterministic() -> None:
    families = build_query_families()
    scenarios = build_scenarios(families, BUDGETS)
    assert len(families) == 12
    assert len(scenarios) == 36

    r1 = run_submodular_benchmark()
    r2 = run_submodular_benchmark()
    assert r1.to_dict() == r2.to_dict()
    assert r1.corpus_documents_total == 24
    assert r1.corpus_documents_covered == 24
    assert r1.scenario_count == 36
    assert r1.turn_count == 108
    assert r1.transition_count == 72


def test_benchmark_empirical_dominance_and_ablation_invariants() -> None:
    report = run_submodular_benchmark()
    for name in STRATEGY_NAMES:
        assert report.strategies[name].budget_violations == 0

    mod = report.strategies["modular_topk_score_order"]
    mmr = report.strategies["mmr_pairwise_score_order"]
    celf_score = report.strategies["submodular_celf_score_order"]
    celf_prefix = report.strategies["submodular_celf_prefix_stable"]

    # Submodular CELF beats both modular top-k and MMR on recall, hit rate, and redundancy.
    assert celf_prefix.multi_aspect_recall_pct > mmr.multi_aspect_recall_pct
    assert mmr.multi_aspect_recall_pct > mod.multi_aspect_recall_pct
    assert celf_prefix.full_constraint_hit_rate_pct > mmr.full_constraint_hit_rate_pct
    assert mmr.full_constraint_hit_rate_pct > mod.full_constraint_hit_rate_pct
    assert celf_prefix.mean_pairwise_redundancy < mmr.mean_pairwise_redundancy
    assert mmr.mean_pairwise_redundancy < mod.mean_pairwise_redundancy

    # Prefix stabilization preserves exact set quality while dramatically boosting KV-cache reuse.
    assert celf_prefix.multi_aspect_recall_pct == celf_score.multi_aspect_recall_pct
    assert celf_prefix.full_constraint_hit_rate_pct == celf_score.full_constraint_hit_rate_pct
    assert celf_prefix.mean_pairwise_redundancy == celf_score.mean_pairwise_redundancy
    assert celf_prefix.mean_objective_value == celf_score.mean_objective_value
    assert (
        celf_prefix.kv_cache_prefix_retention_pct >= celf_score.kv_cache_prefix_retention_pct + 25.0
    )
    assert celf_prefix.kv_cache_prefix_retention_pct > mod.kv_cache_prefix_retention_pct
    assert celf_prefix.kv_cache_prefix_retention_pct > mmr.kv_cache_prefix_retention_pct

    # CELF lazy evaluation achieves substantial evaluation reduction vs naive greedy.
    assert celf_prefix.celf_eval_speedup_pct >= 40.0
    assert celf_prefix.celf_total_evaluations < celf_prefix.naive_total_evaluations


def test_benchmark_cli_writes_json_report(tmp_path: Path) -> None:
    out_path = tmp_path / "exp3-report.json"
    rc = benchmark_main(["--output", str(out_path)])
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["scenario_count"] == 36
    assert payload["corpus_documents_covered"] == 24
    assert payload["strategies"]["submodular_celf_prefix_stable"]["budget_violations"] == 0
