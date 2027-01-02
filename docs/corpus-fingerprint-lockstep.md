# Corpus and policy fingerprint lockstep

## Purpose

The behavior fingerprint (`src/ballast/eval/fingerprint.py`) hashes a conservative superset of the
inputs an evaluation run loads, chunks, or enforces, plus classified answer-affecting settings and
resolved model IDs. The relationship is directional, not an "if and only if" equivalence with answer
changes:

- Identical hashed file contents (after line-ending normalization), selection flags, labels,
  answer-affecting settings, and resolved models produce the same fingerprint.
- Changing any hashed input changes the fingerprint (up to cryptographic hash collision resistance).

Because hashing is conservative over all Python files under `src/ballast` (and related config and
evaluation inputs), a formatting-only or blank-line edit in a non-answer module such as
`src/ballast/eval/dashboard.py` or `src/ballast/obs/viewer.py` flags a baseline stale even when model
answers are unchanged. That false-stale direction is intentional and safe; the fingerprint never
claims that two different hashes imply answers changed. Conversely, the documented provenance and
dependency limits below are stated explicitly rather than assumed away.

Corpus file selection is owned by `ballast.core.corpus.iter_corpus_paths` (`src/ballast/core/corpus.py`),
and frontmatter strictness is resolved by `ballast.core.corpus.resolve_strict_frontmatter`.
Fingerprint hashing and the evaluation CLI share those exact functions rather than maintaining
separate glob rules.

## Corpus selection parity

`iter_corpus_paths(corpus_dir)` selects recursively and returns paths sorted by resolved corpus
relative POSIX path:

- Included: `.md` and `.txt` files (case-insensitive suffix such as `.MD` or `.TXT`), top-level and
  nested, including directories whose names contain dots (for example `subdir.with.dot/doc.md`).
- Excluded: filenames `README.md` or `README.txt` (case-insensitive), any file or directory path
  component starting with `_` or `.` (both lexical and resolved relative parts), non-corpus suffixes
  (`.json`, `.bak`, and so on), and entries whose resolved path escapes the resolved corpus root.
- Directory containment and deduplication: traversal never descends into a directory that resolves
  outside the resolved corpus root, and tracks `visited_dirs` by resolved directory path so linked
  directories are indexed at most once. When a directory junction and a real directory resolve to
  the same directory, only one lexical directory spelling is traversed (LIFO stack order).
- Direct single-file helpers (`load_document`, `load_documents_for_paths`) parse whatever paths they
  are given; selection filtering is applied by `iter_corpus_paths`, `_iter_corpus_entries`, and
  `load_corpus`. `load_corpus` loads the entry paths from `_iter_corpus_entries` (the same entry list
  backing `iter_corpus_paths`), applying `strict_frontmatter` parsing to each.

Frontmatter behavior (`src/ballast/core/corpus.py`):

- `resolve_strict_frontmatter(corpus_dir, strict_frontmatter)` returns `False` when the argument is
  `None` and otherwise the supplied boolean (uniform `False` default).
- With `strict_frontmatter=False`, files missing frontmatter fields load with deterministic local
  provenance (`source="local"`, `url="local:<rel>"`, `published="undated"`) and title from metadata,
  first Markdown H1, or humanized stem. Unknown YAML keys are warned about and dropped; a `---` block
  with no recognized keys is kept in the document body as text.
- With `strict_frontmatter=True`, all four required fields (`source`, `url`, `published`, `title`)
  must be present and non-empty, otherwise `ValueError` is raised and the run fails closed.

Because `behavior_fingerprint` hashes every file selected by `iter_corpus_paths` and includes
`strict_frontmatter` in its preimage, a selected file that would fail strict parsing is still hashed
(fail-closed parity: editing it changes the fingerprint and its strict-load failure is also reflected
by the recorded strict mode in ledger metadata).

## Line-ending normalization

The loader reads corpus text with Python universal newlines, which converts CRLF and lone CR to LF
before parsing. To keep fingerprints equal across Windows and POSIX checkouts (`.gitattributes` only
covers hook scripts), every text file digest in the fingerprint preimage normalizes bytes with CRLF
to LF and lone CR to LF before SHA-256 (`_lf_text_bytes`). This applies in all three hash sites:

1. `policy_sha256` in `_resolve_policy_input`.
2. Each `files` row digest (source/config, golden/labels, and corpus files).
3. Each `corpus_only_digest` row digest.

Byte values 0x0D and 0x0A never appear inside UTF-8 multibyte sequences, so this byte-level
normalization is UTF-8 safe and yields identical hashes for LF, CRLF, and lone-CR encodings of the
same text. Policy content is still hashed as text bytes without parsing YAML.

## Run CLI options and shared resolution

`src/ballast/eval/run_cli.py` resolves corpus and policy options at the start of `main()` before
`Settings()`, `build_index`, or `create_client` run:

- `BALLAST_EVAL_CORPUS_DIR`: optional path to the corpus directory. Empty or unset uses
  `ballast.core.ingest.CORPUS_DIR` (repository `corpus/`).
- `BALLAST_EVAL_STRICT_FRONTMATTER`: empty or unset resolves through `resolve_strict_frontmatter`
  (`False` default). Case-insensitive `1`, `true`, `yes` select `True`; `0`, `false`, `no` select
  `False`. Any other non-empty value raises `ValueError` before settings or client construction.
- `BALLAST_EVAL_POLICY_PATH`: optional path to a policy YAML file. Empty or unset selects the bundled
  default policy (`src/ballast/gateway/policy.yaml`). A set value is validated by
  `ballast.gateway.policy.load_rules` (raising `FileNotFoundError` or `ValueError` on failure) before
  settings or index construction, passed to `HookContext(..., policy_path=...)` so `compose_post`
  builds the policy post-hook from that file, and passed to `run_metadata` for hashing.

`run_cli.main()` passes the same resolved `corpus_dir` and `strict` boolean to `build_index`,
`chunk_corpus`, and `run_metadata`, and passes the same `policy_path` to `HookContext` and
`run_metadata`. `runner.run_evaluation` itself does not load corpus files: it receives the `store`
and `process` callables built by `run_cli`. The separate matrix entrypoint
(`src/ballast/eval/matrix.py`) continues to index `CORPUS_DIR` directly and is outside this CLI
lockstep contract.

`run_cli.main()` computes run metadata (and its behavior fingerprint) before `build_index` builds
the index, and computes metadata again after the evaluation loop and calibration. Before any
embedder, vector store, index, response cache, or model client is constructed, it validates model
identifiers (`validate_run_model_inputs`): `embed_model`, any non-null `openai_model`, and every
resolved role model in the active registry must pass `validate_model_identifier_value`. Invalid
model values exit with status 1 and a static message that never echoes the raw value, before any
indexing or model call. `run_metadata` applies the same model validators plus label/token validators
to `answer_settings`, `models`, `judge_model`, hook names, and `provider`, and raises `ValueError`
naming only the field (never the raw value) for local paths, backslashes, drive or UNC paths,
dot-segment paths, URLs, or common key-like shapes. Legacy `_CONFIG_FIELDS` values come from that
validated `answer_settings` map: common path and key shapes are rejected, while `home/someone` and
`ghp_...` still pass validation and can be written into a ledger row if supplied.

Each `run_cli.main()` evaluation creates a brand-new temporary index directory
(`tempfile.mkdtemp(prefix="ballast-eval-index-")`) outside the repository and outside any configured
`chroma_dir`, and passes it explicitly as `get_store(settings.vector_store, chroma_dir=eval_index_dir)`.
The run therefore never reads from or writes to a user's persisted Chroma database: stale chunks
from deleted documents or unrelated folders in a saved `chroma_dir` cannot appear in evaluation
retrieval, and the user database contents are never modified. The temporary directory cleanup in
`finally` (via `shutil.rmtree(..., ignore_errors=True)`) on normal completion, failed-case exit,
and exceptions is best-effort. On Windows the temporary directory can remain on disk until later,
after open handles close, and is never read by later runs; user database files are never deleted.
Because `chroma_dir` is never consulted by evaluation runs, its value remains classified
`not_answer_affecting` and its reason text in `SETTINGS_CLASSIFICATION` states this directly.

`run_cli.main()` writes the results summary JSON file once, before judge calibration runs, so a
calibration failure still preserves the finished paid results file, prints why the ledger was not
updated, and exits with status 1 without appending a ledger row. Calibration judge agreement is
computed into a separate `ledger_metrics` dict passed to `append_entry` and does not mutate
`result.metrics`, so the saved results JSON `metrics` and the printed `metrics:` summary lines are
identical (judge agreement is recorded in the ledger row). For a non-subset run whose end-of-run
fingerprint differs from its start-of-run fingerprint (an input file changed while the run was
executing), it keeps the results summary file, prints both short fingerprints and the results path
with an explicit `ledger row NOT written` reason, skips `append_entry`, prints the normal summary,
and exits with status 1 after the summary (even when zero cases failed). Subset runs also skip the
committed ledger.

Existing CLI flags (`--limit`, `--only`, `--category`) and the zero-argument `main()` signature are
unchanged. `run_metadata(settings, registry)` records `answer_settings` and passes the supplied
`settings` and `registry.models` into `behavior_fingerprint`, so the recorded fingerprint always
describes the settings and models that produced the row. Passing settings and models that match the
ambient defaults with explicit default corpus/policy arguments produces the exact same fingerprint
as `behavior_fingerprint()` with ambient defaults.

## Gate freshness, settings, model, metric, and provider checks

`src/ballast/eval/gate.py` resolves current settings and the resolved model map once per `main()` call
for the requested provider (`--provider`, `BALLAST_EVAL_GATE_PROVIDER`, or default `anthropic`) via
`resolve_settings_and_models_for_provider(provider)`:

- It starts from `Settings()` (ambient environment and optional `.env`, like `run_cli`), overrides
  `llm_provider` to the requested provider when different, and resolves role models through
  `create_registry(settings)` for `anthropic` and `openai` (non-LLM provider bucket labels use
  `ModelRegistry` defaults). An invalid `OPENAI_MODEL` override fails the gate cleanly with exit 1
  and no traceback. Gate failure output never prints settings values or environment dumps.
- `_fingerprint_matches(recorded)` keeps its one-positional-argument call signature and compares
  `behavior_fingerprint` computed with those resolved settings and models (plus resolved corpus,
  strict, and policy overrides when any `BALLAST_EVAL_*` override environment variable is non-empty)
  against `recorded`.

Only the four documented historical rows get legacy handling, and they are recognised solely by
canonical whole-row SHA-256 hash (`KNOWN_LEGACY_ROW_SHA256` in `src/ballast/eval/gate.py`). The pure
helper `historical_row_sha256(row)` computes SHA-256 over UTF-8 bytes of
`json.dumps(dict(row), sort_keys=True, separators=(",", ":"), ensure_ascii=False)`. The four expected
hashes, computed from the four rows currently carried verbatim in `eval/history.jsonl`, are:

| Historical commit ref and UTC timestamp | Canonical whole-row SHA-256 |
|---|---|
| `7059b34` at `2026-06-27T01:47:12.499358+00:00` | `c3733fe3042abef9a97ea4c57505fbb7933c514940254b1094005eeab0e76fea` |
| `f9a27d8` at `2026-07-02T20:21:43.744804+00:00` | `54109239b24f378c16a6c8471f6a3b749df128e05e66d2a92009a1e5fd7c3e3a` |
| `5550495` at `2026-08-16T13:03:47.851371+00:00` | `95633fb9f55da009bdab2ad90b0d820974ea99aeefcc92fe22b720568b15f97b` |
| `a14a51c` at `2026-12-30T21:13:47.746793+00:00` | `f72572c90051f8381b3375dfe8e89e88c4e902e043fc5da2215aaae14262049a` |

The first three rows were carried verbatim from the initial public snapshot `c4229e8` (their commit
objects are absent from public history; the runner there used only ClaudeClient and default Claude
models), and `a14a51c` was recorded by public pull request 46 as a full default Claude evaluation.
Matching requires every field of the parsed JSON object to match the stored row byte-for-byte after
canonicalization: a changed commit ID (short, full, prefix-only, or case variant), an added `provider`,
`schema_version` (including `null`), `behavior_fingerprint`, or unknown extra key, or a changed
`timestamp`, `metrics` value, `n`, or `intervals` value produces a different hash and never matches.
There is no fallback to commit SHA, SHA prefix, SHA plus timestamp, or missing `schema_version`.
Explicit valid `provider` metadata still wins provider attribution for every row; only exact
hash-matching rows without `provider` receive the documented `anthropic` fallback (`_is_known_legacy_entry`
and `attribute_entry_provider`).

Those four rows use legacy commit-window staleness (`commits_behind` at most
`BALLAST_EVAL_GATE_MAX_BEHIND`, default 3) and optional legacy metrics (`check_gate` without v2
completeness requirements), and skip settings and model map requirements. For every non-historical
row, `_metadata_failures`, `_settings_and_model_failures`, and `_v2_metric_failures` add hard
`failures` bullets, so `BALLAST_EVAL_GATE_ALLOW_STALE=1` and `BALLAST_EVAL_GATE_MAX_BEHIND` never waive
schema, fingerprint format, settings, model, or required metric failures.

Baseline comparison points (`_is_complete_baseline_entry`) are selected from prior attributable rows
for the same provider, newest first, and must have numeric `failed_cases` equal to zero. Non-historical
rows must additionally carry every metric in `V2_REQUIRED_METRICS` with a finite numeric value; a
damaged intermediate row (for example missing `faithfulness_mean`) is skipped as a comparison point
so the next complete earlier run is compared instead. The four hash-matched historical rows keep
their existing baseline role (they predate `judge_agreement` and full metric coverage). Latest-row
selection itself is unchanged (newest attributable row for the requested provider).

Every non-historical row must satisfy all of the following (none of which is waived by
`BALLAST_EVAL_GATE_ALLOW_STALE=1`, which waives staleness only):

- `schema_version` is exact integer `2` (`True`, `"2"`, `2.0`, `1`, `3`, `null`, or a missing key are
  all rejected), and `behavior_fingerprint` is a 64-character lowercase hex string.
- `provider` is a present, well-formed provider string (missing or malformed `provider` is unreadable
  and is never defaulted). If any ledger row strictly after the selected row for the requested
  provider has unreadable provider attribution (malformed, missing, or non-object row), the gate
  fails and refuses to fall back to the older selected row.
- `answer_settings` is present with keys exactly equal to the answer-affecting fields applicable to
  the requested provider, and values equal to current `answer_affecting_settings` for that provider.
  Each differing setting adds a failure bullet naming only the setting name (never its value).
  Missing or extra keys add bullets naming the missing or extra key names.
- `models` is present and matches the current resolved model map role for role; differences add
  bullets naming the model role.
- Every metric in `V2_REQUIRED_METRICS` (17 names: the 14 unconditional runner metrics, both
  `citation_support_precision_mean` and `citation_support_recall_mean`, and `judge_agreement`) is
  present and a finite non-boolean number. An all-refused run produces no citation scores in
  `runner.summarize`, so its v2 row fails with a clear `citation metrics unmeasured (all questions
  refused or no citation cases)` message naming each missing citation metric, with no `KeyError` or
  traceback. Metric thresholds and regression checks in `check_gate` and `detect_regressions` still
  apply on top of these checks.
- An empty or unreadable ledger, or a ledger with no matching row for the requested provider, fails
  closed with exit code 1 and an explicit `no matching ledger result` diagnostic (never skipped).

Settings classification (`SETTINGS_CLASSIFICATION` in `src/ballast/eval/fingerprint.py`) maps every
`Settings` field name (`src/ballast/core/config.py`) to `(category, reason)` where category is
`answer_affecting` or `not_answer_affecting`. `validate_settings_classification` raises `ValueError`
for any missing or extra field name or invalid entry, so adding an unclassified field to `Settings`
is caught by tests. Secret values (`anthropic_api_key`, `openai_api_key`), secret identifiers
(`anthropic_secret_id`, `openai_secret_id`), credential/region config (`credential_source`,
`aws_region`, `openai_region`), and local cache/budget path knobs (`prompt_caching`, `cache_enabled`,
`cache_dir`, `cache_ttl_seconds`, `cache_max_entries`, `chroma_dir`, `run_budget_usd`, `eval_cache`,
`eval_cache_path`) are classified `not_answer_affecting` and their values are never written to
preimages, ledger metadata, or gate output. All other 17 fields (provider selection, model override,
offline flag, embedder and embedding model, vector store, retrieval strategy/budgets/pool/rerank/query
transform, retries, context budget, generation prompt, max input chars, and ordered pre/post hooks)
are `answer_affecting`.

Provider applicability is tracked separately in `SETTING_PROVIDER_APPLICABILITY` (validated at import
by `validate_provider_applicability` to cover every `Settings` field with `"all"`, `"openai"`, or
`"anthropic"`): `openai_model` is `"openai"` only and all other fields are `"all"`.
`answer_affecting_field_names(provider=None)` returns all 17 answer-affecting names when no provider
argument is given and the provider-applicable subset when a provider is passed.
`answer_affecting_settings(settings, provider=None)` defaults the effective provider to
`settings.llm_provider` and includes only applicable fields, so a Claude row's `answer_settings` and
preimage omit `openai_model` entirely (and a gate run with `OPENAI_MODEL` set no longer rejects a
matching Claude row for `openai_model`), while OpenAI rows still record and compare `openai_model`.
`behavior_preimage` and `behavior_fingerprint` accept optional `provider=None` and pass it to
`answer_affecting_settings`; `run_metadata` passes its resolved `provider` into both
`behavior_fingerprint` and `answer_affecting_settings`, and gate `_settings_and_model_failures` scopes
expected settings and field names to the requested provider, keeping preimage and recorded
`answer_settings` in lockstep.

## Behavior preimage shape

`behavior_fingerprint(root=None, *, corpus_dir=None, strict_frontmatter=None,
corpus_root_identity=None, policy_path=None, settings=None, models=None, provider=None)` serializes
`behavior_preimage(...)` as canonical JSON with `ensure_ascii=False`, `separators=(',', ':')`, and
`sort_keys=True`:

```json
{
  "preimage_version": 2,
  "strict_frontmatter": false,
  "corpus_root_identity": "corpus",
  "policy_label": "src/ballast/gateway/policy.yaml",
  "policy_sha256": "<sha256 of LF-normalized policy text bytes>",
  "files": [["logical/key", "<sha256 of LF-normalized text bytes>"]],
  "answer_settings": {"retrieval": "vector"},
  "models": {"generation": "model-id"}
}
```

(The `answer_settings` example above is abbreviated; real preimages contain all classified
answer-affecting fields sorted by key in canonical JSON, and `models` contains all resolved roles.)

- `files` rows are unique `[logical_key, sha256_hex]` pairs sorted by `logical_key`. Corpus logical
  keys are `<corpus_root_identity>/<logical corpus-relative POSIX path>`, computed by lexical
  `path.relative_to(corpus_root)` on each path returned by `iter_corpus_paths(corpus_root)` without
  resolving the individual file path to a symlink target. Consequently, a file symlink alias such
  as `z.md` alongside `c.txt` receives its own logical key and its addition changes the fingerprint,
  matching the loader seeing an additional document entry. Non-corpus logical keys are
  repository-relative POSIX paths.
- Non-corpus `files` coverage is Python and YAML files recursively under `src/ballast` (excluding the
  bundled policy file `src/ballast/gateway/policy.yaml`), `eval/golden.jsonl`, `eval/labels.jsonl`
  (when present, judge labels affect required `judge_agreement` and therefore evaluation scores),
  and `thresholds.yaml` (when present). Bundled policy content is represented once by `policy_sha256`
  (and `policy_label`) so it is neither double-counted nor hashed when an unused default policy file
  changes while a custom `policy_path` is active.
- `policy_label` is `"custom-policy"` when a custom `policy_path` is supplied, otherwise the logical
  repository-relative path of the default policy (or `"default-policy"` if resolved outside `root`).
  The custom path string itself is never placed in the preimage. Policy bytes are LF-normalized then
  hashed without parsing YAML, so moving a custom policy file with identical text does not change
  `policy_sha256`, and LF versus CRLF line endings hash identically.
- `corpus_root_identity` validation requires a non-empty relative POSIX identifier with no leading
  or trailing whitespace, backslashes, empty/`.`/`..` segments, or `:` characters. Default identity
  is the repository-relative POSIX path when inside `root` (normally `corpus`), else the corpus
  directory base name (`corpus_root.name`).
- `answer_settings` holds only applicable `answer_affecting` classified settings for the effective
  provider with validated, JSON-safe values (lists preserve hook order; `Path` values use POSIX form;
  strings are restricted to safe model identifiers or short label tokens). `models` maps each logical
  model role to its resolved model ID string, sorted by role. Secret and secret-ID values are
  classified `not_answer_affecting` and excluded from these maps. Common path and key shapes are
  rejected by validation, but values such as `home/someone` or `ghp_...` still pass and can appear
  in recorded metadata if supplied; `scripts/secret_scan.py` separately scans committed files for
  common key patterns. `corpus_root_identity` is also checked against key-like prefixes in addition
  to its relative-path identifier rules.

Collision boundary: two different external directories that share the same folder name and are
hashed without an explicit `corpus_root_identity` receive the same logical identity label. If their
file contents also match, their fingerprints intentionally match (identical logical corpus
content); if their file contents differ, their content hashes differ and fingerprints differ.
Absolute host paths never enter the preimage, and common absolute path shapes are rejected by
metadata validation.

Ledger `run_metadata` fields on schema v2 rows include `corpus_root_identity` (string),
`strict_frontmatter` (boolean), `policy_sha256` (hex digest of LF-normalized policy text bytes),
`answer_settings` (dict of answer-affecting setting values), and `models` (dict of resolved role to
model ID), alongside the legacy top-level `_CONFIG_FIELDS` keys for readability. `ledger.append_entry`
merges non-reserved metadata keys at row top level and continues to reject reserved keys (`sha`,
`timestamp`, `metrics`, `intervals`, `n`).

## Documented provenance and dependency limits (no behavior change)

These conservative provenance and scope limits are intentional and documented as limits of the
fingerprint rather than changed in code:

- External folder rename and identity label: for an external `corpus_dir` outside the repository,
  `corpus_root_identity` defaults to the folder base name (`corpus_root.name`). Renaming the external
  folder to a different name therefore changes the fingerprint even with byte-identical files and
  unchanged answers. Moving the folder under a different parent while keeping the same folder name
  keeps default identity (and fingerprint, for identical contents) unchanged. Callers wanting a
  fixed label across renames pass an explicit `corpus_root_identity`.
- Custom policy label: `policy_label` in the preimage is `"custom-policy"` whenever a custom
  `policy_path` argument is supplied, versus the bundled relative path label when the default policy
  is selected. Passing a byte-identical (or LF-equivalent) copy of the default policy via `policy_path`
  therefore changes `policy_label` and the fingerprint even though `policy_sha256` is identical and
  answers are unchanged. Callers and maintainers keep a stable corpus folder name and policy
  selection for a baseline. Both effects are false-stale only; neither can make stale or altered
  content pass as fresh.
- Folder junctions and deterministic path ordering: adding a folder junction (directory link)
  inside the document folder can change which logical paths are selected or hashed and therefore
  changes the fingerprint even when the loaded document set and answers are unchanged. This is a
  false-stale over-inclusion only, never a false-fresh pass. File rows in the preimage are sorted
  deterministically by logical relative POSIX path (`_behavior_entries` sorts by logical key and
  `corpus_only_digest` sorts rows by `rel_posix`), independent of operating system directory listing
  order, so two machines listing the same files in different order produce identical fingerprints.
  Ordered settings such as `pre_hooks` and `post_hooks` deliberately keep their list order because
  hook execution order affects answers.
- Provider SDK service address environment variables: service addresses read directly by provider
  SDK libraries from environment variables such as `ANTHROPIC_BASE_URL` and `OPENAI_BASE_URL` are
  not recorded in run metadata or preimages and are not compared by the gate; `Settings` deliberately
  has no base URL fields. This is excluded alongside endpoint configuration for credential and
  endpoint hygiene. Consequence: changing a non-default SDK-read base URL override is outside
  fingerprint coverage and does not change `behavior_fingerprint`, so operators must pin and verify
  provider endpoint configuration explicitly whenever they change service endpoints.
- Calibration judge agreement in result summaries: results summary JSON is saved before judge
  calibration so paid results survive a calibration outage; `judge_agreement` is added to the
  ledger row metrics and is absent from the results file `metrics` unless already present in runner
  metrics. Console `metrics:` lines always print the saved results file metrics unchanged.

## Dependency lockfile and library version limit

`requirements.lock` and installed package/library versions are not hashed in the fingerprint
preimage (no lockfile path appears in `files` or other preimage fields). An embedding or runtime
library version upgrade therefore does not by itself change `behavior_fingerprint`. Dependency
reproducibility is guarded separately by `requirements.lock` and strict lock verification
(`BALLAST_STRICT_LOCK=1`, lock version checks in `tests/test_repro_env.py`, and `pip check`), not by
the behavior fingerprint.

## Corpus-only digest

`corpus_only_digest(corpus_dir)` takes the corpus directory itself (for example `<repo>/corpus`, not
the repository parent directory) and returns SHA-256 hex of UTF-8 canonical JSON
(`ensure_ascii=False`, `separators=(',', ':')`, `sort_keys=True`) over rows
`[[rel_posix, sha256_lf_text_bytes], ...]` sorted by `rel_posix`, computed over exactly
`iter_corpus_paths(corpus_dir)` selection:

- `rel_posix` is `path.relative_to(corpus_root).as_posix()` on the logical folder-relative path
  without resolving entry-level file symlinks, so distinct logical names such as `c.txt` and an alias
  `z.md` each contribute their own row rather than being deduplicated by resolved target.
- Each row digest is SHA-256 of LF-normalized text bytes (`_lf_text_bytes`), so LF, CRLF, and lone-CR
  files with identical text produce the same digest.
- Scope includes nested and case-insensitive `.md`/`.txt` files and excludes README files and
  underscore/dot-prefixed components, matching `iter_corpus_paths`.

Note that `src/ballast/eval/metrics/exposure.py` also defines a function named `corpus_sha256(chunks)`
that hashes chunk content for retrieval exposure; it is a different function over different inputs
and must not be substituted for `corpus_only_digest`. Callers needing the corpus-only selection
digest should import and call `ballast.eval.fingerprint.corpus_only_digest(corpus_dir)` directly on
the actual corpus directory evaluated.
