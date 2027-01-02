# Corpus and policy fingerprint lockstep

## Purpose

The behavior fingerprint (`src/ballast/eval/fingerprint.py`) must change if and only if the inputs
that an evaluation run loads, chunks, or enforces change, and must never go stale on inputs the run
ignores. Corpus file selection is owned by `ballast.core.corpus.iter_corpus_paths`, and frontmatter
strictness is resolved by `ballast.core.corpus.resolve_strict_frontmatter`. Fingerprint hashing and
the evaluation CLI share those exact functions rather than maintaining separate glob rules.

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
  `load_corpus`. `load_corpus` loads exactly the entries from `_iter_corpus_entries` (the same entry
  list backing `iter_corpus_paths`), applying `strict_frontmatter` parsing to each.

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

`src/ballast/eval/gate.py` `_fingerprint_matches` calls `behavior_fingerprint()` with zero arguments
when none of the three override environment variables is set (preserving existing monkeypatches and
default ledger behavior). When any override variable is non-empty, it resolves the same options
through the `run_cli` helpers and compares against `behavior_fingerprint` for that resolved corpus,
strict mode, and policy path, so custom-root or custom-policy runs are judged fresh against the
inputs they actually evaluated.

Existing CLI flags (`--limit`, `--only`, `--category`) and the zero-argument `main()` signature are
unchanged. Subset runs still skip the committed ledger. `run_metadata(settings, registry)` with no
optional corpus or policy arguments calls `behavior_fingerprint()` with no arguments, so existing
zero-argument monkeypatches of `behavior_fingerprint` and default run metadata keep working, and the
explicit defaults (`corpus_dir=CORPUS_DIR, strict_frontmatter=False, policy_path=None`) produce the
exact same fingerprint that `ballast.eval.gate` computes with `behavior_fingerprint()`.

## Behavior preimage shape

`behavior_fingerprint(root=None, *, corpus_dir=None, strict_frontmatter=None,
corpus_root_identity=None, policy_path=None)` serializes a canonical JSON object with
`ensure_ascii=False`, `separators=(',', ':')`, and `sort_keys=True`:

```json
{
  "preimage_version": 2,
  "strict_frontmatter": false,
  "corpus_root_identity": "corpus",
  "policy_label": "src/ballast/gateway/policy.yaml",
  "policy_sha256": "<sha256 of selected policy raw bytes>",
  "files": [["logical/key", "<sha256 of raw file bytes>"]]
}
```

- `files` rows are unique `[logical_key, sha256_hex]` pairs sorted by `logical_key`. Corpus logical
  keys are `<corpus_root_identity>/<resolved corpus-relative POSIX path>`; non-corpus logical keys
  are repository-relative POSIX paths. Corpus suffixes (`.md`, `.txt`) never overlap non-corpus keys
  (`.py`, `.yaml`, `eval/golden.jsonl`, `thresholds.yaml`), and dictionary construction deduplicates
  repeated logical keys (such as a file symlink alias resolving to an already listed target) before
  sorting.
- Non-corpus `files` coverage is `src/ballast/**/*.py`, `eval/golden.jsonl`, `thresholds.yaml` (when
  present), and `src/ballast/**/*.yaml` except the bundled policy file
  `src/ballast/gateway/policy.yaml`. Bundled policy content is represented once by `policy_sha256`
  (and `policy_label`) so it is neither double-counted nor hashed when an unused default policy file
  changes while a custom `policy_path` is active.
- `policy_label` is `"custom-policy"` when a custom `policy_path` is supplied, otherwise the logical
  repository-relative path of the default policy (or `"default-policy"` if resolved outside `root`).
  The custom path string itself is never placed in the preimage, so moving or renaming a custom
  policy file with identical bytes does not change the fingerprint, while editing its content always
  does. Policy bytes are hashed raw without parsing YAML.
- `corpus_root_identity` validation requires a non-empty relative POSIX identifier with no leading
  or trailing whitespace, backslashes, empty/`.`/`..` segments, or `:` characters. Default identity
  is the repository-relative POSIX path when inside `root` (normally `corpus`), else the corpus
  directory name.

Collision boundary: two different external directories that share the same folder name and are
hashed without an explicit `corpus_root_identity` receive the same logical identity label. If their
file contents also match, their fingerprints intentionally match (identical logical corpus
content); if their file contents differ, their content hashes differ and fingerprints differ.
Callers that need to distinguish two same-content external corpora by name pass distinct explicit
`corpus_root_identity` values. Absolute host paths never enter the preimage, and ledger metadata
values never embed local checkout or custom-file absolute paths.

Ledger `run_metadata` fields added alongside existing schema v2 fields: `corpus_root_identity`
(string), `strict_frontmatter` (boolean), and `policy_sha256` (hex digest of the selected policy
bytes). `ledger.append_entry` merges non-reserved metadata keys at row top level and continues to
reject reserved keys (`sha`, `timestamp`, `metrics`, `intervals`, `n`).

## Corpus-only digest and guide `corpus_sha256` compatibility

`corpus_only_digest(corpus_dir)` takes the corpus directory itself (for example `<repo>/corpus`, not
the repository parent directory) and returns SHA-256 hex of UTF-8 canonical JSON
(`ensure_ascii=False`, `separators=(',', ':')`, `sort_keys=True`) over rows
`[[rel_posix, sha256_raw_bytes], ...]` sorted by `rel_posix`, computed over exactly
`iter_corpus_paths(corpus_dir)` selection (keyed by resolved path relative to `corpus_dir`, deduped by
that relative path). Scope therefore includes nested and `.txt` files and case-insensitive suffixes
and excludes README files and underscore/dot-prefixed components, matching `iter_corpus_paths`.

Note that `src/ballast/eval/metrics/exposure.py` also defines a function named `corpus_sha256(chunks)`
that hashes chunk content for retrieval exposure; it is a different function over different inputs
and must not be substituted for `corpus_only_digest`.

Guide exporters that define their own corpus-only digest (for example `guide_export.py` variants
that hash `load_corpus(corpus_root / "corpus")` with LF-normalized file bytes and a repository-root
argument) produce identical values to `corpus_only_digest(corpus_dir)` only when all of these hold:
their argument is converted to the corpus directory itself, files are LF-only (or raw bytes equal
LF-normalized bytes, as in an LF checkout), selection has no duplicate resolved relative path
aliases, and the same canonical JSON row formula is used. For exact cross-tool parity, callers
should import and call `ballast.eval.fingerprint.corpus_only_digest(corpus_dir)` on the actual
corpus directory evaluated.
