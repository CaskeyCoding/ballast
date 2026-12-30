# Same-case comparison and guide export

Ballast item 1309 adds two offline tools:

- `python -m ballast.eval.compare BASELINE CANDIDATE [--allow-subset-match] [--out PATH] [--json]`
- `python -m ballast.eval.guide_export --offline-demo --out PATH`
- `python -m ballast.eval.guide_export --validate PATH`

The tools consume existing result files and public corpus documents. They do not change evaluation
answers, prompts, retrieval, models, gates, golden data, thresholds, or ledger history.

## Strict same-case comparison

`compare_case_results` accepts runner-shaped case dictionaries, `CaseResult` instances, and guide
`per_case` dictionaries. Every input must be non-empty and have unique, non-empty string IDs. By
default, unequal ID sets raise `ValueError`; the CLI reports the missing IDs and exits `2` without
creating an output file. `--allow-subset-match` explicitly compares only the intersection, records
`subset_matched: true`, lists unmatched IDs, and disables every paired interval. The JSON field
`comparison_valid_for_same_case_claim` is true only for a strict, unique, identical-ID comparison.

Runner `latency_s` values are converted to milliseconds. Guide `latency_ms` takes precedence when
both fields are present. Optional citation fields may be absent on legacy inputs. Unmeasured
citation aggregates are omitted from metrics and units rather than filled with a fabricated value.
Raw `CaseResult.error` strings are never exported. Only `failed` and the coarse `error_kind`
categories are retained: provider, timeout, rate limit, context overflow, parse, guardrail, and
other.

Aggregate metrics use `ballast.eval.runner.summarize`, with the optional citation aggregates added
when those fields exist on the installed runner interface. Latencies are exported as
`latency_p50_ms` and `latency_p95_ms`. `over_refused`, `under_refused`, and `failed_cases` are counts,
not ratios. Every metric has a canonical unit and direction.

Paired intervals are limited to the six score means and `mean_cost_usd`. They require the full,
identical, non-null per-case sample. Latency percentiles, rates, and counts never receive a paired
interval. Win, loss, and tie counts exclude null pairs and sum to `paired_observation_count`; ties
use exact equality within absolute tolerance `1e-12`. Bootstrap bounds use 1,000 resamples, a 95%
percentile interval, ten-decimal rounding, and the frozen seed
`sha256(f"{baseline_id}\0{candidate_id}\0{metric}")` prefix.

Input files may be a result JSON object containing `cases`, a bare case list, or line-delimited
`.jsonl` case records.

## Guide schema and validation layers

The frozen schema revision is `1.0.0`:

- `docs/schemas/guide-export-v1.schema.json`
- `docs/schemas/guide-export.sample.json`

`EnvelopeModel` in `ballast.eval.guide_models` expresses the structural schema constraints and closed
object field sets. `validate_semantics` ports the frozen semantic checks and issue codes.
`validate_envelope` applies both layers and raises `GuideExportError`, a `ValueError` subclass, when
either fails.

The test fixture set contains 19 schema-invalid envelopes and 17 semantic-invalid envelopes. Tests
require all 19 to fail Pydantic validation, all 17 to pass it, and every semantic-invalid envelope to
produce exactly the manifest's semantic code set. The original regression sample is also rejected.
The corrected sample passes against the real repository corpus.

Chunk resolution is in-process through the real `load_corpus` and `chunk_document` functions with
default `max_tokens=256` and `overlap_tokens=40`. A citation must resolve by its complete chunk ID,
its excerpt must occur inside that resolved chunk and public source document, its metadata must
match the chunk, and its SHA-256 must match the excerpt. Bracketed answer references such as
`[diversification#0]` must occur in that example's citations. There is no bypass for unresolved or
tampered citations.

## Evidence and verification flags

Builders derive `verified_live` and `verified_comparison`; evidence inputs containing
`verified_live`, `verified_comparison`, or `content_sha256` are rejected. Synthetic evidence cannot
be labeled `live_paid_eval`. Maintainer attestation defaults to false and is set only by an explicit
`attestations={run_id: non_empty_reference}` mapping. An attestation for an unknown run ID is an
error.

A live run is verified only when it is full, non-synthetic, has clean per-case evidence, zero failed
cases, known golden and corpus hashes, generation and judge model identities, and proven zero
cache-served LLM calls. `cached_replies` is the shared `CachingClient.hits` count across answer,
judge, and hook traffic. It is a conservative strict proxy for replayed answers, not a golden-case
count. Zero is proven when `cached_replies == 0`, or when `eval_cache_enabled` is false and the count
is null or zero. Cache enabled with an unknown count is unproven. Legacy rows with missing cache
evidence fail closed. Subset runs selected by limit, ID, or category must set `is_subset: true` and
cannot be verified live.

Schema v2 ledger metadata is read from top-level row keys with `.get()`. Legacy v1 rows may omit
`schema_version`, `behavior_fingerprint`, cache metadata, judge agreement, and citation metrics.
`judge_model` precedence is an explicit real-metadata override, top-level `judge_model`,
`models["judge"]`, then `models["grader"]`. Optional metrics and units are omitted together when
unmeasured. Ledger `p50_latency_s` and `p95_latency_s` are converted to milliseconds.

A comparison is verified only when both runs are verified live, IDs are identical and unique, golden
and corpus hashes are known and equal, judge models match, and all eleven non-provider configuration
keys are known and equal. Config differences and caveats are derived only by the frozen helpers so
round-trip validation remains exact.

## Corpus and golden digests

`corpus_only_digest(corpus_root)` hashes the actual loader-selected documents beneath
`corpus_root/corpus`. It canonically hashes sorted `(relative_posix_path, file_sha256)` pairs. Paths
are relative to the corpus directory, and text file bytes are LF-normalized before hashing for
cross-platform checkout stability. The same corpus-only digest is used for `input_ref.corpus_sha256`
and `provenance.corpus.corpus_sha256`.

This digest is distinct from `behavior_fingerprint`, which also covers source, policy, golden, and
threshold material. The behavior fingerprint is retained separately as nullable provenance.
`provenance.corpus.source` records bundled versus caller-supplied public input. The provenance note
records root kind and resolved `strict_frontmatter`; these details are not added as ad-hoc caveats.

Golden files use SHA-256 over LF-normalized bytes. Synthetic in-memory golden records instead use
the canonical compact JSON SHA-256 of the record list. A caller supplies exactly one golden path,
hash, or record list.

After PR 32, corpus selection and this digest must move to the shared `iter_corpus_paths` selector in
lockstep, including nested `.md` and `.txt` files and its exclusion rules. Stable corpus root identity
and resolved strict-frontmatter mode must remain explicit. No PR 32 or PR 38 integration is claimed
by this document.

## Offline demo and safe writes

`run_offline_guide_demo_examples` executes the real gateway and RAG graph with `FakeLLMClient` and
the hashing embedder. The default deterministic settings use `size`, `pii`, and `injection` input
hooks and the schema output hook. It produces:

- `block`: an input guardrail block with no model call;
- `unsupported`: an insufficient-evidence fallback refusal without a gateway block;
- `cited`: an answer with excerpts verified from real cited chunks;
- `self_heal`: an extra example with at least one rewrite and a final answer.

All four are `synthetic: true`, use `evidence_kind: offline_fake_llm`, and have null latency and cost.
Guard outcomes contain only stage, hook, action, and rule. Path nodes are allowlisted, and trace
payloads, reasons, prompts, and local trace paths are excluded.

`write_guide_export` validates structure and semantics, serializes LF JSON with two-space indentation
and a trailing newline, then scans the complete serialized text with the built-in secret and leak
patterns plus local path and trace-directory patterns. It never loads private leak terms. Only after
all checks pass does it atomically replace the target with `os.replace`. A failure removes the
temporary file and leaves an existing target unchanged.

CLI validation returns `0` for valid input, `1` for structural or semantic validation failure, and
`2` for unreadable JSON or invalid builder arguments. `--no-guide-preset` permits custom envelopes
without the required primary `cited`, `unsupported`, and `block` scenarios. `--attest RUN_ID=REF` is
repeatable for explicit maintainer references.

## Reviewed candidate boundary

Implementation and the offline compatibility probe used reviewed PR 38 draft head
`f9ccbda8094de3d586e3ed243134d11cd9c617a8`, whose independent verdict was GO with Critical 0,
Important 0, and Minor 1. This additive change has no merge dependency on PR 38 and does not import
`ballast.eval.fingerprint`.

Integration with PR 38 is not claimed. The final merged interface on `main` must be re-verified after
PR 38 merges before making that claim. Live evaluation is outside this tool's offline verification;
any future exported live data must come from separately approved maintainer runs.
