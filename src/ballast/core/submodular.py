"""Budgeted monotone submodular context packing and KV-cache prefix stability.

Standard top-k retrieval packs context by raw modular score, which over-allocates tokens to
near-duplicate chunks from one dominant document while starving secondary query constraints, and
re-orders chunks on every turn as scores shift (invalidating leading KV-cache prefixes).

This module provides a pure-stdlib budgeted monotone submodular context packer and prefix-cache
stabilizer compatible with Ballast's `RetrieverLike` protocol:

- `estimate_tokens`: deterministic lightweight subword-aware token cost estimator (>= 1).
- `SubmodularObjective`: monotone, normalized, submodular utility combining concave probabilistic
  aspect-coverage saturation and facility-location TF-IDF cosine diversity.
- `pack_submodular_knapsack`: Krause-Guestrin Cost-Effective Lazy Greedy (CELF) evaluating both
  unit-cost and gain-per-token density branches under a strict token budget.
- `stabilize_prefix_order`: preserves retained chunks from the previous turn at the front in their
  prior relative order, followed by new chunks in canonical `(source_stem, chunk_index)` order,
  maximizing exact leading prefix-cache token reuse without altering set utility.
- `SubmodularRetriever`: `RetrieverLike` wrapper adding budgeted submodular packing and optional
  prefix-cache stabilization around any base retriever.
"""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from ballast.core.retrieve import RetrieverLike, source_stem
from ballast.core.store import Retrieved

_WORD_OR_PUNCT_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\sA-Za-z0-9]")
_TERM_RE = re.compile(r"[a-z0-9]+")
_CLAUSE_SPLIT_RE = re.compile(r"[;\n]+|\s+\?\s+")

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "before",
        "between",
        "both",
        "but",
        "by",
        "can",
        "compare",
        "compared",
        "could",
        "do",
        "does",
        "each",
        "for",
        "from",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "not",
        "of",
        "on",
        "one",
        "or",
        "other",
        "our",
        "out",
        "over",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "through",
        "to",
        "too",
        "under",
        "up",
        "using",
        "versus",
        "vs",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "without",
        "would",
        "you",
        "your",
    }
)


def estimate_tokens(text: str) -> int:
    """Estimate token cost deterministically without an external tokenizer (>= 1)."""
    pieces = _WORD_OR_PUNCT_RE.findall(text)
    if not pieces:
        return 1
    total = 0
    for piece in pieces:
        if len(piece) <= 6:
            total += 1
        else:
            total += math.ceil(len(piece) / 5)
    return max(1, total)


def _normalize_term(raw: str) -> str:
    """Apply lightweight deterministic suffix normalization for lexical matching."""
    tok = raw.lower()
    if len(tok) > 5 and tok.endswith("ies"):
        return f"{tok[:-3]}y"
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _tokenize_terms(text: str, *, drop_stop_words: bool = True) -> list[str]:
    """Extract normalized alphanumeric terms from text."""
    out: list[str] = []
    for raw in _TERM_RE.findall(text.lower()):
        if len(raw) < 2:
            continue
        if drop_stop_words and raw in _STOP_WORDS:
            continue
        norm = _normalize_term(raw)
        if drop_stop_words and norm in _STOP_WORDS:
            continue
        out.append(norm)
    return out


@dataclass(frozen=True)
class QueryAspect:
    """One weighted query constraint or aspect for submodular coverage."""

    name: str
    terms: frozenset[str]
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("aspect name must be non-empty")
        if not self.terms:
            raise ValueError("aspect terms must be non-empty")
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            raise ValueError(f"aspect weight must be finite and > 0, got {self.weight}")


def decompose_query_aspects(
    query: str,
    aspects: Sequence[QueryAspect | str] | None = None,
) -> tuple[QueryAspect, ...]:
    """Build non-empty weighted query aspects from explicit specs or a raw query string.

    When `aspects` is provided, each `QueryAspect` or string becomes one aspect group. When
    `aspects` is omitted, semicolon/newline-delimited clauses become aspect groups if more than
    one informative clause exists; otherwise each unique informative query term becomes its own
    aspect so single-sentence queries still reward multi-term coverage over repetition.
    """
    built: list[QueryAspect] = []
    if aspects is not None:
        for idx, item in enumerate(aspects):
            if isinstance(item, QueryAspect):
                built.append(item)
            else:
                terms = frozenset(_tokenize_terms(item)) or frozenset(
                    _tokenize_terms(item, drop_stop_words=False)
                )
                if not terms:
                    continue
                built.append(QueryAspect(name=f"aspect_{idx}", terms=terms, weight=1.0))
    else:
        clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(query) if part.strip()]
        if len(clauses) > 1:
            for idx, clause in enumerate(clauses):
                terms = frozenset(_tokenize_terms(clause)) or frozenset(
                    _tokenize_terms(clause, drop_stop_words=False)
                )
                if terms:
                    built.append(QueryAspect(name=f"clause_{idx}", terms=terms, weight=1.0))
        if not built:
            unique_terms = list(dict.fromkeys(_tokenize_terms(query)))
            if not unique_terms:
                unique_terms = list(dict.fromkeys(_tokenize_terms(query, drop_stop_words=False)))
            for term in unique_terms:
                built.append(QueryAspect(name=f"term:{term}", terms=frozenset({term}), weight=1.0))

    if not built:
        built.append(QueryAspect(name="default", terms=frozenset({"query"}), weight=1.0))

    total_weight = sum(a.weight for a in built)
    return tuple(
        QueryAspect(name=a.name, terms=a.terms, weight=a.weight / total_weight) for a in built
    )


def _cosine_sparse(vec_a: Mapping[str, float], vec_b: Mapping[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = 0.0
    for term, weight in vec_a.items():
        other = vec_b.get(term)
        if other is not None:
            dot += weight * other
    if dot <= 0.0:
        return 0.0
    return 1.0 if dot >= 1.0 else dot


@dataclass
class _IncrementalState:
    """Mutable incremental state for O(|A| + |V|) marginal gain evaluation during CELF."""

    residuals: list[float]
    max_sims: list[float]
    selected_indices: set[int]


class SubmodularObjective:
    """Monotone submodular coverage + facility-location diversity objective F(S | q).

    For a candidate pool V and weighted aspect set A:

        F(S) = sum_{a in A} w_a * (1 - prod_{e in S} (1 - p(e, a)))
             + (lambda / |V|) * sum_{u in V} max_{e in S} sim(u, e)

    where p(e, a) in [0, 1] is the aspect-coverage probability of candidate e for aspect a,
    sim(u, e) in [0, 1] is L2-normalized TF-IDF cosine similarity, and max over the empty set is
    0.0. Both terms are normalized (F(empty) = 0), strictly monotone, and strictly submodular,
    so their non-negative sum is normalized, monotone, and submodular.
    """

    def __init__(
        self,
        texts: Mapping[str, str],
        *,
        query: str = "",
        aspects: Sequence[QueryAspect | str] | None = None,
        diversity_weight: float = 0.25,
        coverage_sharpness: float = 3.0,
    ) -> None:
        if not math.isfinite(diversity_weight) or diversity_weight < 0.0:
            raise ValueError(f"diversity_weight must be finite and >= 0, got {diversity_weight}")
        if not math.isfinite(coverage_sharpness) or coverage_sharpness <= 0.0:
            raise ValueError(f"coverage_sharpness must be finite and > 0, got {coverage_sharpness}")

        self._candidate_ids: tuple[str, ...] = tuple(texts.keys())
        self._id_to_index: dict[str, int] = {
            cid: idx for idx, cid in enumerate(self._candidate_ids)
        }
        self._aspects: tuple[QueryAspect, ...] = decompose_query_aspects(query, aspects)
        self._aspect_weights: tuple[float, ...] = tuple(a.weight for a in self._aspects)
        self._diversity_weight: float = diversity_weight
        self._coverage_sharpness: float = coverage_sharpness

        n_docs = len(self._candidate_ids)
        self._diversity_scale: float = (diversity_weight / n_docs) if n_docs > 0 else 0.0

        # Tokenize candidate documents and build corpus-pool IDF.
        term_counts: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for cid in self._candidate_ids:
            tokens = _tokenize_terms(texts[cid])
            counts = Counter(tokens)
            term_counts.append(counts)
            df.update(counts.keys())

        default_idf = math.log(1.0 + n_docs + 1.0) + 0.5
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs + 1.0) / (freq + 1.0)) + 0.5 for term, freq in df.items()
        }

        # Build L2-normalized TF-IDF vectors for every candidate.
        tfidf_vecs: list[dict[str, float]] = []
        for counts in term_counts:
            raw_vec = {
                term: (1.0 + math.log(count)) * self._idf.get(term, default_idf)
                for term, count in counts.items()
                if count > 0
            }
            norm = math.sqrt(sum(v * v for v in raw_vec.values()))
            if norm > 0.0:
                tfidf_vecs.append({term: v / norm for term, v in raw_vec.items()})
            else:
                tfidf_vecs.append({})

        # Precompute symmetric TF-IDF cosine similarity matrix in [0.0, 1.0].
        self._sim_matrix: list[list[float]] = [[0.0] * n_docs for _ in range(n_docs)]
        for i in range(n_docs):
            vec_i = tfidf_vecs[i]
            if vec_i:
                self._sim_matrix[i][i] = 1.0
            for j in range(i + 1, n_docs):
                sim = _cosine_sparse(vec_i, tfidf_vecs[j])
                self._sim_matrix[i][j] = sim
                self._sim_matrix[j][i] = sim

        # Build L2-normalized TF-IDF vector for each aspect and compute p(e, a) in [0.0, 1.0].
        n_aspects = len(self._aspects)
        self._cov_probs: list[tuple[float, ...]] = []
        aspect_vecs: list[dict[str, float]] = []
        aspect_idf_totals: list[float] = []
        for aspect in self._aspects:
            raw_a = {t: self._idf.get(t, default_idf) for t in aspect.terms}
            aspect_idf_totals.append(sum(raw_a.values()))
            norm_a = math.sqrt(sum(v * v for v in raw_a.values()))
            if norm_a > 0.0:
                aspect_vecs.append({t: v / norm_a for t, v in raw_a.items()})
            else:
                aspect_vecs.append({})

        for doc_idx in range(n_docs):
            counts = term_counts[doc_idx]
            doc_vec = tfidf_vecs[doc_idx]
            probs: list[float] = []
            for a_idx in range(n_aspects):
                aspect = self._aspects[a_idx]
                idf_total = aspect_idf_totals[a_idx]
                if idf_total <= 0.0:
                    probs.append(0.0)
                    continue
                matched_idf = 0.0
                for term in aspect.terms:
                    tf = counts.get(term, 0)
                    if tf > 0:
                        matched_idf += self._idf.get(term, default_idf) * (tf / (tf + 1.0))
                recall_score = matched_idf / idf_total
                cos_score = _cosine_sparse(doc_vec, aspect_vecs[a_idx])
                combined = 0.7 * recall_score + 0.3 * cos_score
                if combined <= 0.0:
                    prob = 0.0
                else:
                    prob = 1.0 - math.exp(-coverage_sharpness * combined)
                    prob = min(1.0, max(0.0, prob))
                probs.append(prob)
            self._cov_probs.append(tuple(probs))

    @classmethod
    def from_retrieved(
        cls,
        candidates: Sequence[Retrieved],
        *,
        query: str = "",
        aspects: Sequence[QueryAspect | str] | None = None,
        diversity_weight: float = 0.25,
        coverage_sharpness: float = 3.0,
    ) -> SubmodularObjective:
        """Construct an objective directly from `Retrieved` chunks (title + heading + text)."""
        texts: dict[str, str] = {}
        for item in candidates:
            cid = item.chunk.chunk_id
            if cid not in texts:
                texts[cid] = f"{item.chunk.title} {item.chunk.heading_path} {item.chunk.text}"
        return cls(
            texts,
            query=query,
            aspects=aspects,
            diversity_weight=diversity_weight,
            coverage_sharpness=coverage_sharpness,
        )

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return self._candidate_ids

    @property
    def aspects(self) -> tuple[QueryAspect, ...]:
        return self._aspects

    @property
    def diversity_weight(self) -> float:
        return self._diversity_weight

    def _require_index(self, candidate_id: str) -> int:
        idx = self._id_to_index.get(candidate_id)
        if idx is None:
            raise KeyError(f"unknown candidate_id: {candidate_id!r}")
        return idx

    def similarity(self, id_a: str, id_b: str) -> float:
        """Return normalized TF-IDF cosine similarity between two candidates in [0, 1]."""
        return self._sim_matrix[self._require_index(id_a)][self._require_index(id_b)]

    def coverage_probability(self, candidate_id: str, aspect_index: int) -> float:
        """Return p(candidate_id, aspects[aspect_index]) in [0, 1]."""
        return self._cov_probs[self._require_index(candidate_id)][aspect_index]

    def _new_state(self) -> _IncrementalState:
        return _IncrementalState(
            residuals=[1.0] * len(self._aspects),
            max_sims=[0.0] * len(self._candidate_ids),
            selected_indices=set(),
        )

    def _state_for(self, selected_ids: Iterable[str]) -> _IncrementalState:
        state = self._new_state()
        # Sort selected indices so floating-point residual products are strictly order-invariant.
        indices = sorted({self._require_index(cid) for cid in selected_ids})
        for idx in indices:
            self._advance_state(state, idx)
        return state

    def _advance_state(self, state: _IncrementalState, candidate_idx: int) -> None:
        if candidate_idx in state.selected_indices:
            return
        state.selected_indices.add(candidate_idx)
        probs = self._cov_probs[candidate_idx]
        residuals = state.residuals
        for a_idx, prob in enumerate(probs):
            if prob > 0.0:
                residuals[a_idx] *= 1.0 - prob
        if self._diversity_scale > 0.0:
            sims = self._sim_matrix[candidate_idx]
            max_sims = state.max_sims
            for u_idx, sim in enumerate(sims):
                if sim > max_sims[u_idx]:
                    max_sims[u_idx] = sim

    def _marginal_gain_idx(self, state: _IncrementalState, candidate_idx: int) -> float:
        if candidate_idx in state.selected_indices:
            return 0.0
        probs = self._cov_probs[candidate_idx]
        residuals = state.residuals
        weights = self._aspect_weights
        cov_gain = 0.0
        for a_idx, prob in enumerate(probs):
            if prob > 0.0:
                cov_gain += weights[a_idx] * residuals[a_idx] * prob
        div_gain = 0.0
        if self._diversity_scale > 0.0:
            sims = self._sim_matrix[candidate_idx]
            max_sims = state.max_sims
            sum_delta = 0.0
            for u_idx, sim in enumerate(sims):
                diff = sim - max_sims[u_idx]
                if diff > 0.0:
                    sum_delta += diff
            div_gain = self._diversity_scale * sum_delta
        return cov_gain + div_gain

    def evaluate_components(self, selected_ids: Iterable[str]) -> tuple[float, float]:
        """Return `(coverage_value, diversity_value)` for `selected_ids`."""
        state = self._state_for(selected_ids)
        if not state.selected_indices:
            return 0.0, 0.0
        cov = sum(
            w * (1.0 - rem) for w, rem in zip(self._aspect_weights, state.residuals, strict=True)
        )
        div = self._diversity_scale * sum(state.max_sims)
        return cov, div

    def evaluate(self, selected_ids: Iterable[str]) -> float:
        """Evaluate monotone submodular utility F(S | q)."""
        cov, div = self.evaluate_components(selected_ids)
        return cov + div

    def marginal_gain(self, selected_ids: Iterable[str], candidate_id: str) -> float:
        """Return exact marginal gain F(S | {candidate_id}) - F(S)."""
        candidate_idx = self._require_index(candidate_id)
        state = self._state_for(selected_ids)
        return self._marginal_gain_idx(state, candidate_idx)

    def aspect_coverage(self, selected_ids: Iterable[str]) -> dict[str, float]:
        """Return per-aspect probabilistic coverage in [0, 1] for `selected_ids`."""
        state = self._state_for(selected_ids)
        return {
            aspect.name: 1.0 - rem
            for aspect, rem in zip(self._aspects, state.residuals, strict=True)
        }

    def mean_pairwise_similarity(self, selected_ids: Iterable[str]) -> float:
        """Return mean pairwise TF-IDF cosine similarity across distinct selected chunks."""
        indices = list(dict.fromkeys(self._require_index(cid) for cid in selected_ids))
        n = len(indices)
        if n < 2:
            return 0.0
        total = 0.0
        pairs = 0
        for i in range(n):
            row = self._sim_matrix[indices[i]]
            for j in range(i + 1, n):
                total += row[indices[j]]
                pairs += 1
        return total / pairs


@dataclass(frozen=True)
class PackingResult:
    """Output and diagnostics of `pack_submodular_knapsack`."""

    selected_ids: tuple[str, ...]
    objective_value: float
    coverage_value: float
    diversity_value: float
    tokens_used: int
    budget_tokens: int
    winning_branch: str
    unit_objective_value: float
    density_objective_value: float
    celf_evaluations: int
    naive_evaluations: int
    eval_savings_pct: float
    candidate_pool_size: int
    aspect_coverage: dict[str, float]


@dataclass(frozen=True)
class _BranchOutcome:
    selected_ids: tuple[str, ...]
    objective_value: float
    tokens_used: int
    celf_evaluations: int
    naive_evaluations: int


def _run_celf_branch(
    objective: SubmodularObjective,
    feasible_indices: Sequence[int],
    index_costs: Sequence[int],
    budget_tokens: int,
    *,
    by_density: bool,
    max_items: int | None,
) -> _BranchOutcome:
    """Execute one Krause-Guestrin CELF greedy pass (either unit-cost or gain/cost density)."""
    candidate_ids = objective.candidate_ids
    state = objective._new_state()
    remaining = budget_tokens
    selected: list[str] = []
    celf_evals = 0
    naive_evals = 0

    # Priority queue entries: (-priority, candidate_id, last_updated_step, candidate_idx)
    heap: list[tuple[float, str, int, int]] = []
    remaining_indices: set[int] = set()

    # Round 0: evaluate every candidate that fits within the initial budget.
    for idx in feasible_indices:
        cost = index_costs[idx]
        if cost <= remaining:
            gain = objective._marginal_gain_idx(state, idx)
            celf_evals += 1
            naive_evals += 1
            if gain > 0.0:
                prio = (gain / cost) if by_density else gain
                heapq.heappush(heap, (-prio, candidate_ids[idx], 0, idx))
                remaining_indices.add(idx)

    step = 0
    while heap and (max_items is None or len(selected) < max_items):
        neg_prio, cid, last_updated, idx = heapq.heappop(heap)
        cost = index_costs[idx]
        if cost > remaining:
            remaining_indices.discard(idx)
            continue

        if last_updated == step:
            if -neg_prio <= 0.0:
                break
            objective._advance_state(state, idx)
            selected.append(cid)
            remaining -= cost
            remaining_indices.discard(idx)
            step += 1

            # Count how many marginal gains naive greedy would evaluate at this next step.
            if max_items is None or len(selected) < max_items:
                feasible_next = sum(
                    1 for r_idx in remaining_indices if index_costs[r_idx] <= remaining
                )
                naive_evals += feasible_next
        else:
            gain = objective._marginal_gain_idx(state, idx)
            celf_evals += 1
            if gain <= 0.0:
                remaining_indices.discard(idx)
                continue
            prio = (gain / cost) if by_density else gain
            heapq.heappush(heap, (-prio, cid, step, idx))

    selected_tuple = tuple(selected)
    obj_val = objective.evaluate(selected_tuple)
    tokens_used = budget_tokens - remaining
    return _BranchOutcome(
        selected_ids=selected_tuple,
        objective_value=obj_val,
        tokens_used=tokens_used,
        celf_evaluations=celf_evals,
        naive_evaluations=naive_evals,
    )


def pack_submodular_knapsack(
    objective: SubmodularObjective,
    costs: Mapping[str, int],
    budget_tokens: int,
    *,
    max_items: int | None = None,
) -> PackingResult:
    """Pack context chunks under a strict token budget via Krause-Guestrin CELF.

    Evaluates both unit-cost greedy S_unit (highest Delta F) and density greedy S_density
    (highest Delta F / cost) using priority-queue lazy evaluation, then returns
    argmax_{S in {S_unit, S_density}} F(S) with full evaluation and budget diagnostics.
    """
    if budget_tokens < 0:
        raise ValueError(f"budget_tokens must be >= 0, got {budget_tokens}")
    if max_items is not None and max_items < 0:
        raise ValueError(f"max_items must be >= 0, got {max_items}")

    candidate_ids = objective.candidate_ids
    pool_size = len(candidate_ids)

    index_costs: list[int] = []
    for cid in candidate_ids:
        if cid not in costs:
            raise KeyError(f"missing token cost for candidate_id: {cid!r}")
        cost = costs[cid]
        if cost < 1:
            raise ValueError(f"token cost for {cid!r} must be >= 1, got {cost}")
        index_costs.append(cost)

    if pool_size == 0 or budget_tokens == 0 or max_items == 0:
        return PackingResult(
            selected_ids=(),
            objective_value=0.0,
            coverage_value=0.0,
            diversity_value=0.0,
            tokens_used=0,
            budget_tokens=budget_tokens,
            winning_branch="empty",
            unit_objective_value=0.0,
            density_objective_value=0.0,
            celf_evaluations=0,
            naive_evaluations=0,
            eval_savings_pct=0.0,
            candidate_pool_size=pool_size,
            aspect_coverage=objective.aspect_coverage(()),
        )

    feasible_indices = [idx for idx, cost in enumerate(index_costs) if cost <= budget_tokens]
    if not feasible_indices:
        return PackingResult(
            selected_ids=(),
            objective_value=0.0,
            coverage_value=0.0,
            diversity_value=0.0,
            tokens_used=0,
            budget_tokens=budget_tokens,
            winning_branch="empty",
            unit_objective_value=0.0,
            density_objective_value=0.0,
            celf_evaluations=0,
            naive_evaluations=0,
            eval_savings_pct=0.0,
            candidate_pool_size=pool_size,
            aspect_coverage=objective.aspect_coverage(()),
        )

    unit_branch = _run_celf_branch(
        objective,
        feasible_indices,
        index_costs,
        budget_tokens,
        by_density=False,
        max_items=max_items,
    )
    density_branch = _run_celf_branch(
        objective,
        feasible_indices,
        index_costs,
        budget_tokens,
        by_density=True,
        max_items=max_items,
    )

    eps = 1e-12
    if density_branch.objective_value > unit_branch.objective_value + eps:
        winner = density_branch
        winning_name = "density"
    elif unit_branch.objective_value > density_branch.objective_value + eps:
        winner = unit_branch
        winning_name = "unit"
    else:
        # Exact tie: prefer fewer tokens used, then deterministic lexicographic order.
        if (density_branch.tokens_used, density_branch.selected_ids) <= (
            unit_branch.tokens_used,
            unit_branch.selected_ids,
        ):
            winner = density_branch
            winning_name = "density"
        else:
            winner = unit_branch
            winning_name = "unit"

    total_celf = unit_branch.celf_evaluations + density_branch.celf_evaluations
    total_naive = unit_branch.naive_evaluations + density_branch.naive_evaluations
    savings_pct = 100.0 * (1.0 - (total_celf / total_naive)) if total_naive > 0 else 0.0
    cov_val, div_val = objective.evaluate_components(winner.selected_ids)
    return PackingResult(
        selected_ids=winner.selected_ids,
        objective_value=winner.objective_value,
        coverage_value=cov_val,
        diversity_value=div_val,
        tokens_used=winner.tokens_used,
        budget_tokens=budget_tokens,
        winning_branch=winning_name,
        unit_objective_value=unit_branch.objective_value,
        density_objective_value=density_branch.objective_value,
        celf_evaluations=total_celf,
        naive_evaluations=total_naive,
        eval_savings_pct=savings_pct,
        candidate_pool_size=pool_size,
        aspect_coverage=objective.aspect_coverage(winner.selected_ids),
    )


def canonical_chunk_key(chunk_id: str) -> tuple[str, int, str]:
    """Deterministic `(source_stem, chunk_index, chunk_id)` sort key."""
    stem = source_stem(chunk_id)
    if "#" in chunk_id:
        _, suffix = chunk_id.split("#", 1)
        if suffix.isdigit():
            return (stem, int(suffix), chunk_id)
    return (stem, 0, chunk_id)


def stabilize_prefix_order(
    selected_ids: Iterable[str],
    prior_prefix_ids: Sequence[str] = (),
    *,
    new_chunk_priority: Sequence[str] | Mapping[str, float] | None = None,
) -> tuple[str, ...]:
    """Order selected chunks to maximize exact leading KV-cache prefix reuse across turns.

    Retained chunks from `prior_prefix_ids` appear strictly first in their exact prior index
    order, followed by newly introduced chunks. When `new_chunk_priority` is omitted, new chunks
    are ordered in canonical `(source_stem, chunk_index)` order. When `new_chunk_priority` is
    supplied (for example `packing.selected_ids` in descending marginal-gain CELF selection order
    or a priority mapping), high-permanence anchor chunks are placed ahead of marginal tail chunks
    with canonical `(source_stem, chunk_index)` tie-breaking so future fixed-budget evictions trim
    from the tail instead of invalidating position 0.

    Because `SubmodularObjective.evaluate` is a set function, this ordering preserves F(S_t)
    identically while maximizing exact leading token prefix matches across turns.
    """
    selected_set = set(selected_ids)
    if not selected_set:
        return ()

    ordered: list[str] = []
    seen: set[str] = set()
    for cid in prior_prefix_ids:
        if cid in selected_set and cid not in seen:
            ordered.append(cid)
            seen.add(cid)

    remaining = selected_set - seen
    if new_chunk_priority is None:
        new_ids = sorted(remaining, key=canonical_chunk_key)
    elif isinstance(new_chunk_priority, Mapping):
        new_ids = sorted(
            remaining,
            key=lambda cid: (-new_chunk_priority.get(cid, float("-inf")), canonical_chunk_key(cid)),
        )
    else:
        rank_by_id: dict[str, int] = {}
        for idx, cid in enumerate(new_chunk_priority):
            if cid not in rank_by_id:
                rank_by_id[cid] = idx
        fallback = len(rank_by_id)
        new_ids = sorted(
            remaining,
            key=lambda cid: (rank_by_id.get(cid, fallback), canonical_chunk_key(cid)),
        )
    ordered.extend(new_ids)
    return tuple(ordered)


@dataclass(frozen=True)
class PrefixCacheMetrics:
    """Turn-to-turn exact leading KV-cache prefix overlap measurements."""

    leading_prefix_chunks: int
    leading_prefix_tokens: int
    overlapping_tokens: int
    current_total_tokens: int
    retention_of_overlap_pct: float
    reuse_of_current_pct: float


def prefix_cache_metrics(
    prior_ids: Sequence[str],
    current_ids: Sequence[str],
    token_costs: Mapping[str, int],
) -> PrefixCacheMetrics:
    """Measure exact leading matching prefix token reuse between two consecutive turns."""
    leading_chunks = 0
    leading_tokens = 0
    for prev_id, curr_id in zip(prior_ids, current_ids, strict=False):
        if prev_id != curr_id:
            break
        leading_chunks += 1
        leading_tokens += token_costs[curr_id]

    overlap_ids = set(prior_ids) & set(current_ids)
    overlapping_tokens = sum(token_costs[cid] for cid in overlap_ids)
    current_total = sum(token_costs[cid] for cid in current_ids)
    retention_pct = 100.0 * leading_tokens / overlapping_tokens if overlapping_tokens > 0 else 0.0
    reuse_pct = 100.0 * leading_tokens / current_total if current_total > 0 else 0.0
    return PrefixCacheMetrics(
        leading_prefix_chunks=leading_chunks,
        leading_prefix_tokens=leading_tokens,
        overlapping_tokens=overlapping_tokens,
        current_total_tokens=current_total,
        retention_of_overlap_pct=retention_pct,
        reuse_of_current_pct=reuse_pct,
    )


@dataclass
class SubmodularRetriever:
    """Wrap any `RetrieverLike` with budgeted submodular CELF packing and prefix stabilization."""

    base: RetrieverLike
    budget_tokens: int = 800
    pool: int = 20
    diversity_weight: float = 0.25
    coverage_sharpness: float = 3.0
    stabilize_prefix: bool = True
    stateful_prefix: bool = True
    enforce_k: bool = False
    _last_prefix_ids: tuple[str, ...] = field(default=(), init=False, repr=False)
    last_packing: PackingResult | None = field(default=None, init=False, repr=False)

    @property
    def last_prefix_ids(self) -> tuple[str, ...]:
        return self._last_prefix_ids

    def reset_prefix(self) -> None:
        """Clear stored prior-turn prefix state."""
        self._last_prefix_ids = ()
        self.last_packing = None

    def retrieve(
        self,
        query: str,
        k: int = 4,
        *,
        aspects: Sequence[QueryAspect | str] | None = None,
        budget_tokens: int | None = None,
        prior_prefix_ids: Sequence[str] | None = None,
    ) -> list[Retrieved]:
        """Retrieve a candidate pool from `base`, pack under budget, and order stably."""
        pool_size = max(self.pool, k * 3)
        raw_candidates = self.base.retrieve(query, k=pool_size)
        if not raw_candidates:
            self.last_packing = None
            if self.stateful_prefix:
                self._last_prefix_ids = ()
            return []

        by_id: dict[str, Retrieved] = {}
        deduped: list[Retrieved] = []
        for item in raw_candidates:
            cid = item.chunk.chunk_id
            if cid not in by_id:
                by_id[cid] = item
                deduped.append(item)

        objective = SubmodularObjective.from_retrieved(
            deduped,
            query=query,
            aspects=aspects,
            diversity_weight=self.diversity_weight,
            coverage_sharpness=self.coverage_sharpness,
        )
        costs = {item.chunk.chunk_id: estimate_tokens(item.chunk.text) for item in deduped}
        effective_budget = self.budget_tokens if budget_tokens is None else budget_tokens
        max_items = k if self.enforce_k else None

        packing = pack_submodular_knapsack(
            objective,
            costs,
            effective_budget,
            max_items=max_items,
        )
        self.last_packing = packing

        if self.stabilize_prefix:
            effective_prior: Sequence[str] = (
                prior_prefix_ids
                if prior_prefix_ids is not None
                else (self._last_prefix_ids if self.stateful_prefix else ())
            )
            ordered_ids = stabilize_prefix_order(
                packing.selected_ids,
                effective_prior,
                new_chunk_priority=packing.selected_ids,
            )
        else:
            ordered_ids = tuple(
                sorted(
                    packing.selected_ids,
                    key=lambda cid: (-by_id[cid].score, canonical_chunk_key(cid)),
                )
            )

        if self.stateful_prefix:
            self._last_prefix_ids = ordered_ids

        return [by_id[cid] for cid in ordered_ids]
