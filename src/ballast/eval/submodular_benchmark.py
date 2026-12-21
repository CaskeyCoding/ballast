"""Offline 36-scenario 3-turn submodular context-packing benchmark (Experiment 3).

Runs over all 24 real `corpus/*.md` financial methodology documents in Ballast (12 distinct
multi-aspect 3-turn query families x 3 token budgets B in {350, 550, 800} = 36 deterministic
3-turn scenarios, 108 turns, 72 turn-to-turn transitions).

Compares four context-packing strategies on the exact same BM25 candidate pool per turn:

1. `modular_topk_score_order`: baseline top-k filling budget sorted by raw BM25 score.
2. `mmr_pairwise_score_order`: Maximal Marginal Relevance (pairwise cosine penalty), score-ordered.
3. `submodular_celf_score_order`: Krause-Guestrin CELF monotone submodular knapsack, score-ordered.
4. `submodular_celf_prefix_stable`: CELF knapsack + `stabilize_prefix_order` KV-cache stability.

Runs completely offline with zero API keys and deterministic outputs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ballast.core.bm25 import BM25
from ballast.core.chunk import Chunk, chunk_document
from ballast.core.corpus import load_corpus
from ballast.core.retrieve import source_stem
from ballast.core.store import Retrieved
from ballast.core.submodular import (
    SubmodularObjective,
    canonical_chunk_key,
    estimate_tokens,
    pack_submodular_knapsack,
    prefix_cache_metrics,
    stabilize_prefix_order,
)

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[3] / "corpus"
BUDGETS: tuple[int, ...] = (350, 550, 800)
CHUNK_MAX_WORDS = 80
CHUNK_OVERLAP_WORDS = 20
CANDIDATE_POOL_SIZE = 32
MMR_ALPHA = 0.65
DIVERSITY_WEIGHT = 0.25
COVERAGE_SHARPNESS = 3.0

STRATEGY_NAMES: tuple[str, ...] = (
    "modular_topk_score_order",
    "mmr_pairwise_score_order",
    "submodular_celf_score_order",
    "submodular_celf_prefix_stable",
)


@dataclass(frozen=True)
class TurnSpec:
    """One turn within a 3-turn multi-aspect query family."""

    turn_index: int
    query: str
    aspect_queries: tuple[str, ...]
    target_sources: tuple[str, ...]


@dataclass(frozen=True)
class QueryFamily:
    """A 3-turn progressively refined multi-constraint query family."""

    family_id: str
    title: str
    turns: tuple[TurnSpec, TurnSpec, TurnSpec]


@dataclass(frozen=True)
class BenchmarkScenario:
    """One deterministic 3-turn scenario = (query family, token budget)."""

    scenario_id: str
    family_id: str
    budget_tokens: int
    turns: tuple[TurnSpec, TurnSpec, TurnSpec]


@dataclass(frozen=True)
class TurnOutcome:
    """Measured metrics for one turn under one strategy."""

    scenario_id: str
    family_id: str
    budget_tokens: int
    turn_index: int
    strategy: str
    selected_ids: tuple[str, ...]
    tokens_used: int
    objective_value: float
    multi_aspect_recall_pct: float
    full_constraint_hit: bool
    pairwise_redundancy: float
    celf_evaluations: int
    naive_evaluations: int
    leading_prefix_tokens: int | None
    overlapping_tokens: int | None
    prefix_retention_pct: float | None
    prefix_reuse_of_current_pct: float | None


@dataclass(frozen=True)
class StrategyMetrics:
    """Aggregate metrics for one strategy across all scenarios (or one budget slice)."""

    strategy: str
    turns_evaluated: int
    transitions_evaluated: int
    transitions_with_overlap: int
    multi_aspect_recall_pct: float
    full_constraint_hit_rate_pct: float
    mean_pairwise_redundancy: float
    kv_cache_prefix_retention_pct: float
    kv_cache_prefix_retention_weighted_pct: float
    kv_cache_prefix_reuse_of_current_pct: float
    mean_objective_value: float
    mean_tokens_used: float
    budget_utilization_pct: float
    budget_violations: int
    celf_total_evaluations: int
    naive_total_evaluations: int
    celf_eval_speedup_pct: float


@dataclass(frozen=True)
class SubmodularBenchmarkReport:
    """Full deterministic output of Experiment 3."""

    corpus_documents_total: int
    corpus_documents_covered: int
    corpus_chunk_count: int
    chunk_max_words: int
    chunk_overlap_words: int
    candidate_pool_size: int
    family_count: int
    budgets: tuple[int, ...]
    scenario_count: int
    turn_count: int
    transition_count: int
    strategies: dict[str, StrategyMetrics]
    by_budget: dict[str, dict[str, StrategyMetrics]]
    outcomes: tuple[TurnOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "corpus_documents_total": self.corpus_documents_total,
            "corpus_documents_covered": self.corpus_documents_covered,
            "corpus_chunk_count": self.corpus_chunk_count,
            "chunk_max_words": self.chunk_max_words,
            "chunk_overlap_words": self.chunk_overlap_words,
            "candidate_pool_size": self.candidate_pool_size,
            "family_count": self.family_count,
            "budgets": list(self.budgets),
            "scenario_count": self.scenario_count,
            "turn_count": self.turn_count,
            "transition_count": self.transition_count,
            "strategies": {name: asdict(metrics) for name, metrics in self.strategies.items()},
            "by_budget": {
                budget: {name: asdict(metrics) for name, metrics in strat_map.items()}
                for budget, strat_map in self.by_budget.items()
            },
            "outcomes": [asdict(outcome) for outcome in self.outcomes],
        }


def _make_family(
    family_id: str,
    title: str,
    aspect_pairs: tuple[tuple[str, str], tuple[str, str], tuple[str, str], tuple[str, str]],
) -> QueryFamily:
    """Build a 3-turn progressive refinement family from 4 (source_stem, aspect_query) pairs."""
    turns: list[TurnSpec] = []
    for turn_idx, count in ((1, 2), (2, 3), (3, 4)):
        active = aspect_pairs[:count]
        sources = tuple(src for src, _ in active)
        queries = tuple(q for _, q in active)
        combined = "; ".join(queries)
        turns.append(
            TurnSpec(
                turn_index=turn_idx,
                query=combined,
                aspect_queries=queries,
                target_sources=sources,
            )
        )
    return QueryFamily(
        family_id=family_id,
        title=title,
        turns=(turns[0], turns[1], turns[2]),
    )


def build_query_families() -> tuple[QueryFamily, ...]:
    """Build 12 distinct multi-aspect 3-turn query families covering all 24 corpus documents."""
    return (
        _make_family(
            "f01_starter_foundation",
            "Starter financial foundation and cash safety",
            (
                ("emergency-fund", "emergency fund liquid cash reserve essential living expenses"),
                (
                    "credit-and-debt-basics",
                    "high-interest credit card debt APR minimum payments",
                ),
                ("deposit-insurance", "FDIC bank deposit insurance coverage limit 250000"),
                (
                    "retirement-accounts",
                    "401k IRA Roth employer retirement match tax advantages",
                ),
            ),
        ),
        _make_family(
            "f02_passive_fund_costs",
            "Low-cost passive fund selection and compounding",
            (
                ("index-funds", "passive index fund market benchmark tracking diversification"),
                ("fees-and-expense-ratios", "annual expense ratio sales loads fee drag net return"),
                (
                    "etfs-vs-mutual-funds",
                    "ETF intraday exchange trading versus mutual fund net asset value",
                ),
                ("compound-interest", "compound interest Rule of 72 long-term earnings growth"),
            ),
        ),
        _make_family(
            "f03_inflation_and_safe_yield",
            "Inflation defense and fixed-income safety",
            (
                (
                    "inflation-and-purchasing-power",
                    "Consumer Price Index inflation purchasing power real return",
                ),
                (
                    "treasury-securities",
                    "U.S. Treasury securities TIPS principal adjustment Series I bonds",
                ),
                (
                    "bonds-and-fixed-income",
                    "bond interest-rate risk duration maturity credit risk",
                ),
                ("deposit-insurance", "FDIC insured bank savings account safety limit"),
            ),
        ),
        _make_family(
            "f04_portfolio_lifecycle",
            "Asset allocation, diversification, and lifecycle horizon",
            (
                (
                    "asset-allocation",
                    "asset allocation stocks bonds cash periodic rebalancing target mix",
                ),
                (
                    "diversification",
                    "diversification spreading holdings across asset classes concentration risk",
                ),
                (
                    "time-horizon-and-goals",
                    "investment time horizon goal-based planning near-term versus decades",
                ),
                (
                    "risk-and-return",
                    "risk and return volatility tolerance recovery from market declines",
                ),
            ),
        ),
        _make_family(
            "f05_behavioral_discipline",
            "Behavioral discipline and repeatable scheduling",
            (
                (
                    "market-timing-and-behavior",
                    "market timing missing strongest trading days panic selling behavior",
                ),
                (
                    "dollar-cost-averaging",
                    "dollar-cost averaging fixed schedule regular contributions",
                ),
                (
                    "process-over-outcome",
                    "repeatable decision process over short-term random outcome quality",
                ),
                ("emergency-fund", "liquid emergency cash avoids forced selling during downturn"),
            ),
        ),
        _make_family(
            "f06_backtest_and_skill",
            "Backtest rigor, luck versus edge, and stress testing",
            (
                (
                    "honest-backtesting",
                    "survivorship bias look-ahead bias out-of-sample backtest trading costs",
                ),
                (
                    "luck-versus-edge",
                    "Deflated Sharpe Ratio multiple testing luck versus real investing skill",
                ),
                (
                    "stress-testing-decisions",
                    "replaying historical market crashes deterministic stress-testing rules",
                ),
                (
                    "intellectual-honesty-in-investing",
                    "intellectual honesty net of costs admitting model error openly",
                ),
            ),
        ),
        _make_family(
            "f07_fraud_and_verification",
            "Fraud screening and explicit trust boundaries",
            (
                (
                    "avoiding-investment-fraud",
                    "Ponzi scheme affinity fraud unregistered seller guaranteed return red flags",
                ),
                (
                    "trust-what-you-can-verify",
                    "explicit trust boundary verifiable evidence versus weak noisy signals",
                ),
                (
                    "intellectual-honesty-in-investing",
                    "preferring evidence over compelling narrative avoiding false confidence",
                ),
                (
                    "process-over-outcome",
                    "documented repeatable rule evaluation independent of lucky outcomes",
                ),
            ),
        ),
        _make_family(
            "f08_retirement_compounding",
            "Retirement accounts and multi-decade compounding",
            (
                (
                    "retirement-accounts",
                    "401k traditional IRA Roth tax-advantaged retirement accounts",
                ),
                (
                    "compound-interest",
                    "starting early compound interest Rule of 72 reinvested earnings",
                ),
                (
                    "fees-and-expense-ratios",
                    "expense ratio SEC fee drag compounding reduction over decades",
                ),
                (
                    "time-horizon-and-goals",
                    "long retirement time horizon shifting allocation as goal nears",
                ),
            ),
        ),
        _make_family(
            "f09_fixed_income_balance",
            "Fixed-income mechanics and equity volatility balance",
            (
                (
                    "bonds-and-fixed-income",
                    "government municipal corporate bonds principal interest-rate sensitivity",
                ),
                (
                    "risk-and-return",
                    "higher expected return requires volatility risk tolerance trade-off",
                ),
                (
                    "asset-allocation",
                    "rebalancing stock and bond portfolio allocation swings",
                ),
                (
                    "treasury-securities",
                    "Treasury bills notes bonds TreasuryDirect low credit risk benchmark",
                ),
            ),
        ),
        _make_family(
            "f10_debt_to_index_investing",
            "Debt payoff versus scheduled index investing",
            (
                (
                    "credit-and-debt-basics",
                    "revolving credit card borrowing APR interest charges credit score",
                ),
                (
                    "compound-interest",
                    "compounding high-interest debt against borrower versus saving early",
                ),
                (
                    "dollar-cost-averaging",
                    "automated fixed-dollar investing schedule reduces timing anxiety",
                ),
                (
                    "index-funds",
                    "low-cost passive index fund broad market equity exposure",
                ),
            ),
        ),
        _make_family(
            "f11_decision_robustness",
            "Empirical robustness under historical shocks",
            (
                (
                    "stress-testing-decisions",
                    "deterministic historical crash replay exposing decision rule flaws",
                ),
                (
                    "trust-what-you-can-verify",
                    "verifiable high-trust inputs separated from monitored noisy context",
                ),
                (
                    "honest-backtesting",
                    "garden of forking paths out-of-sample testing realistic trading frictions",
                ),
                (
                    "luck-versus-edge",
                    "adjusting track record for number of trials separating skill from noise",
                ),
            ),
        ),
        _make_family(
            "f12_vehicle_and_defense",
            "Pooled fund diversification, inflation, and scam defense",
            (
                (
                    "etfs-vs-mutual-funds",
                    "pooled mutual funds and exchange-traded funds basket of securities",
                ),
                (
                    "diversification",
                    "reducing single-company concentration risk across sectors and regions",
                ),
                (
                    "inflation-and-purchasing-power",
                    "cash losing real value to CPI inflation over time",
                ),
                (
                    "avoiding-investment-fraud",
                    "checking regulator registration avoiding rushed unsolicited scams",
                ),
            ),
        ),
    )


def build_scenarios(
    families: Sequence[QueryFamily] | None = None,
    budgets: Sequence[int] = BUDGETS,
) -> tuple[BenchmarkScenario, ...]:
    """Expand query families across budgets into 36 deterministic 3-turn scenarios."""
    active_families = families if families is not None else build_query_families()
    scenarios: list[BenchmarkScenario] = []
    for family in active_families:
        for budget in budgets:
            scenarios.append(
                BenchmarkScenario(
                    scenario_id=f"{family.family_id}_b{budget}",
                    family_id=family.family_id,
                    budget_tokens=budget,
                    turns=family.turns,
                )
            )
    return tuple(scenarios)


class CorpusBM25Retriever:
    """Offline BM25 retriever over real chunked `corpus/*.md` documents."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks: dict[str, Chunk] = {c.chunk_id: c for c in chunks}
        self._bm25 = BM25().fit(
            [(c.chunk_id, f"{c.title} {c.heading_path} {c.text}") for c in chunks]
        )

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return tuple(self._chunks.values())

    def retrieve(self, query: str, k: int = 36) -> list[Retrieved]:
        hits = self._bm25.search(query, k=k)
        return [Retrieved(chunk=self._chunks[cid], score=score) for cid, score in hits]


def _pack_modular_topk(
    candidates: Sequence[Retrieved],
    costs: Mapping[str, int],
    budget_tokens: int,
) -> tuple[str, ...]:
    """Greedy baseline: iterate candidates in raw score order and take any that fit."""
    remaining = budget_tokens
    selected: list[str] = []
    for item in candidates:
        cid = item.chunk.chunk_id
        cost = costs[cid]
        if cost <= remaining:
            selected.append(cid)
            remaining -= cost
    return tuple(selected)


def _pack_mmr_pairwise(
    candidates: Sequence[Retrieved],
    objective: SubmodularObjective,
    costs: Mapping[str, int],
    budget_tokens: int,
    *,
    alpha: float = MMR_ALPHA,
) -> tuple[str, ...]:
    """Maximal Marginal Relevance baseline under the same token budget, score-ordered."""
    if not candidates or budget_tokens <= 0:
        return ()
    score_by_id = {item.chunk.chunk_id: item.score for item in candidates}
    max_score = max((item.score for item in candidates), default=1.0)
    norm_scores = {
        cid: (score / max_score if max_score > 0.0 else 0.0) for cid, score in score_by_id.items()
    }

    remaining = budget_tokens
    selected: list[str] = []
    unselected = [item.chunk.chunk_id for item in candidates]

    while unselected:
        best_cid: str | None = None
        best_val = float("-inf")
        for cid in unselected:
            if costs[cid] > remaining:
                continue
            max_sim = max((objective.similarity(cid, s) for s in selected), default=0.0)
            mmr_score = alpha * norm_scores[cid] - (1.0 - alpha) * max_sim
            if mmr_score > best_val + 1e-12:
                best_val = mmr_score
                best_cid = cid
        if best_cid is None:
            break
        selected.append(best_cid)
        remaining -= costs[best_cid]
        unselected.remove(best_cid)

    selected.sort(key=lambda cid: (-score_by_id[cid], canonical_chunk_key(cid)))
    return tuple(selected)


def _aggregate_strategy(
    strategy: str,
    outcomes: Sequence[TurnOutcome],
) -> StrategyMetrics:
    n_turns = len(outcomes)
    transitions = [o for o in outcomes if o.overlapping_tokens is not None]
    with_overlap = [
        o for o in transitions if o.overlapping_tokens is not None and o.overlapping_tokens > 0
    ]

    mean_recall = sum(o.multi_aspect_recall_pct for o in outcomes) / n_turns if n_turns else 0.0
    hit_rate = (
        100.0 * sum(1 for o in outcomes if o.full_constraint_hit) / n_turns if n_turns else 0.0
    )
    mean_red = sum(o.pairwise_redundancy for o in outcomes) / n_turns if n_turns else 0.0

    mean_retention = (
        sum(o.prefix_retention_pct for o in with_overlap if o.prefix_retention_pct is not None)
        / len(with_overlap)
        if with_overlap
        else 0.0
    )
    total_leading = sum(
        o.leading_prefix_tokens for o in with_overlap if o.leading_prefix_tokens is not None
    )
    total_overlap = sum(
        o.overlapping_tokens for o in with_overlap if o.overlapping_tokens is not None
    )
    weighted_retention = 100.0 * total_leading / total_overlap if total_overlap > 0 else 0.0
    mean_reuse = (
        sum(
            o.prefix_reuse_of_current_pct
            for o in transitions
            if o.prefix_reuse_of_current_pct is not None
        )
        / len(transitions)
        if transitions
        else 0.0
    )

    mean_obj = sum(o.objective_value for o in outcomes) / n_turns if n_turns else 0.0
    mean_tokens = sum(o.tokens_used for o in outcomes) / n_turns if n_turns else 0.0
    util_pct = (
        100.0 * sum(o.tokens_used / o.budget_tokens for o in outcomes) / n_turns if n_turns else 0.0
    )
    violations = sum(1 for o in outcomes if o.tokens_used > o.budget_tokens)

    total_celf = sum(o.celf_evaluations for o in outcomes)
    total_naive = sum(o.naive_evaluations for o in outcomes)
    speedup = 100.0 * (1.0 - total_celf / total_naive) if total_naive > 0 else 0.0

    return StrategyMetrics(
        strategy=strategy,
        turns_evaluated=n_turns,
        transitions_evaluated=len(transitions),
        transitions_with_overlap=len(with_overlap),
        multi_aspect_recall_pct=round(mean_recall, 2),
        full_constraint_hit_rate_pct=round(hit_rate, 2),
        mean_pairwise_redundancy=round(mean_red, 4),
        kv_cache_prefix_retention_pct=round(mean_retention, 2),
        kv_cache_prefix_retention_weighted_pct=round(weighted_retention, 2),
        kv_cache_prefix_reuse_of_current_pct=round(mean_reuse, 2),
        mean_objective_value=round(mean_obj, 4),
        mean_tokens_used=round(mean_tokens, 2),
        budget_utilization_pct=round(util_pct, 2),
        budget_violations=violations,
        celf_total_evaluations=total_celf,
        naive_total_evaluations=total_naive,
        celf_eval_speedup_pct=round(speedup, 2),
    )


def run_submodular_benchmark(
    corpus_dir: Path | None = None,
    *,
    budgets: Sequence[int] = BUDGETS,
    pool_size: int = CANDIDATE_POOL_SIZE,
) -> SubmodularBenchmarkReport:
    """Run the full 36-scenario 3-turn benchmark over all 24 real Ballast corpus docs."""
    target_dir = corpus_dir if corpus_dir is not None else DEFAULT_CORPUS_DIR
    docs = load_corpus(target_dir)
    doc_stems = {d.path.stem for d in docs}

    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(
            chunk_document(
                doc,
                max_tokens=CHUNK_MAX_WORDS,
                overlap_tokens=CHUNK_OVERLAP_WORDS,
            )
        )
    all_costs = {c.chunk_id: estimate_tokens(c.text) for c in chunks}
    retriever = CorpusBM25Retriever(chunks)

    families = build_query_families()
    covered_docs = {
        src for family in families for turn in family.turns for src in turn.target_sources
    }
    missing_docs = covered_docs - doc_stems
    if missing_docs:
        raise ValueError(f"benchmark targets unknown corpus docs: {sorted(missing_docs)}")

    scenarios = build_scenarios(families, budgets)
    outcomes: list[TurnOutcome] = []

    for scenario in scenarios:
        prior_by_strategy: dict[str, tuple[str, ...]] = {name: () for name in STRATEGY_NAMES}
        for turn in scenario.turns:
            candidates = retriever.retrieve(turn.query, k=pool_size)
            score_by_id = {item.chunk.chunk_id: item.score for item in candidates}
            pool_costs = {
                item.chunk.chunk_id: all_costs[item.chunk.chunk_id] for item in candidates
            }
            objective = SubmodularObjective.from_retrieved(
                candidates,
                query=turn.query,
                aspects=turn.aspect_queries,
                diversity_weight=DIVERSITY_WEIGHT,
                coverage_sharpness=COVERAGE_SHARPNESS,
            )

            # Strategy 1: Modular top-k sorted by raw BM25 score.
            modular_ids = _pack_modular_topk(candidates, pool_costs, scenario.budget_tokens)

            # Strategy 2: MMR pairwise diversity sorted by raw BM25 score.
            mmr_ids = _pack_mmr_pairwise(candidates, objective, pool_costs, scenario.budget_tokens)

            # Strategies 3 & 4 share the exact CELF submodular knapsack solution.
            celf_pack = pack_submodular_knapsack(objective, pool_costs, scenario.budget_tokens)
            celf_score_ids = tuple(
                sorted(
                    celf_pack.selected_ids,
                    key=lambda cid: (-score_by_id[cid], canonical_chunk_key(cid)),
                )
            )
            celf_prefix_ids = stabilize_prefix_order(
                celf_pack.selected_ids,
                prior_by_strategy["submodular_celf_prefix_stable"],
                new_chunk_priority=celf_pack.selected_ids,
            )

            strategy_outputs: dict[str, tuple[tuple[str, ...], int, int]] = {
                "modular_topk_score_order": (modular_ids, 0, 0),
                "mmr_pairwise_score_order": (mmr_ids, 0, 0),
                "submodular_celf_score_order": (
                    celf_score_ids,
                    celf_pack.celf_evaluations,
                    celf_pack.naive_evaluations,
                ),
                "submodular_celf_prefix_stable": (
                    celf_prefix_ids,
                    celf_pack.celf_evaluations,
                    celf_pack.naive_evaluations,
                ),
            }

            target_set = set(turn.target_sources)
            for name in STRATEGY_NAMES:
                selected_ids, celf_evals, naive_evals = strategy_outputs[name]
                selected_sources = {source_stem(cid) for cid in selected_ids}
                covered_count = len(target_set & selected_sources)
                recall_pct = 100.0 * covered_count / len(target_set)
                full_hit = covered_count == len(target_set)
                tokens_used = sum(all_costs[cid] for cid in selected_ids)
                obj_val = objective.evaluate(selected_ids)
                redundancy = objective.mean_pairwise_similarity(selected_ids)

                prior_ids = prior_by_strategy[name]
                if turn.turn_index > 1:
                    pm = prefix_cache_metrics(prior_ids, selected_ids, all_costs)
                    lead_tok: int | None = pm.leading_prefix_tokens
                    ovlp_tok: int | None = pm.overlapping_tokens
                    ret_pct: float | None = round(pm.retention_of_overlap_pct, 2)
                    reuse_pct: float | None = round(pm.reuse_of_current_pct, 2)
                else:
                    lead_tok = None
                    ovlp_tok = None
                    ret_pct = None
                    reuse_pct = None

                prior_by_strategy[name] = selected_ids
                outcomes.append(
                    TurnOutcome(
                        scenario_id=scenario.scenario_id,
                        family_id=scenario.family_id,
                        budget_tokens=scenario.budget_tokens,
                        turn_index=turn.turn_index,
                        strategy=name,
                        selected_ids=selected_ids,
                        tokens_used=tokens_used,
                        objective_value=round(obj_val, 6),
                        multi_aspect_recall_pct=round(recall_pct, 2),
                        full_constraint_hit=full_hit,
                        pairwise_redundancy=round(redundancy, 6),
                        celf_evaluations=celf_evals,
                        naive_evaluations=naive_evals,
                        leading_prefix_tokens=lead_tok,
                        overlapping_tokens=ovlp_tok,
                        prefix_retention_pct=ret_pct,
                        prefix_reuse_of_current_pct=reuse_pct,
                    )
                )

    overall_strategies = {
        name: _aggregate_strategy(name, [o for o in outcomes if o.strategy == name])
        for name in STRATEGY_NAMES
    }
    by_budget: dict[str, dict[str, StrategyMetrics]] = {}
    for budget in budgets:
        by_budget[str(budget)] = {
            name: _aggregate_strategy(
                name,
                [o for o in outcomes if o.strategy == name and o.budget_tokens == budget],
            )
            for name in STRATEGY_NAMES
        }

    return SubmodularBenchmarkReport(
        corpus_documents_total=len(docs),
        corpus_documents_covered=len(covered_docs),
        corpus_chunk_count=len(chunks),
        chunk_max_words=CHUNK_MAX_WORDS,
        chunk_overlap_words=CHUNK_OVERLAP_WORDS,
        candidate_pool_size=pool_size,
        family_count=len(families),
        budgets=tuple(budgets),
        scenario_count=len(scenarios),
        turn_count=len(scenarios) * 3,
        transition_count=len(scenarios) * 2,
        strategies=overall_strategies,
        by_budget=by_budget,
        outcomes=tuple(outcomes),
    )


def format_markdown_report(report: SubmodularBenchmarkReport) -> str:
    """Format a compact Markdown table summarizing Experiment 3 results."""
    lines = [
        "# Experiment 3: Budgeted Submodular Context Packing & Prefix-Cache Stability",
        "",
        (
            f"Corpus: {report.corpus_documents_covered}/{report.corpus_documents_total} docs "
            f"({report.corpus_chunk_count} chunks) | "
            f"{report.scenario_count} scenarios ({report.family_count} families x "
            f"budgets {list(report.budgets)}) | {report.turn_count} turns"
        ),
        "",
        (
            "| Strategy | Aspect Recall (%) | Full-Constraint Hit (%) | "
            "Pairwise Redundancy | Prefix Retention (%) | CELF Speedup (%) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in STRATEGY_NAMES:
        m = report.strategies[name]
        speedup = f"{m.celf_eval_speedup_pct:.2f}%" if m.naive_total_evaluations > 0 else "n/a"
        lines.append(
            f"| `{name}` | {m.multi_aspect_recall_pct:.2f}% | "
            f"{m.full_constraint_hit_rate_pct:.2f}% | {m.mean_pairwise_redundancy:.4f} | "
            f"{m.kv_cache_prefix_retention_pct:.2f}% | {speedup} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        "--json-out",
        dest="output",
        type=Path,
        default=None,
        help="Write full JSON benchmark report to this path.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional path to write a Markdown summary table.",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=None,
        help="Optional override path for corpus markdown directory.",
    )
    args = parser.parse_args(argv)

    report = run_submodular_benchmark(corpus_dir=args.corpus_dir)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    md = format_markdown_report(report)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
