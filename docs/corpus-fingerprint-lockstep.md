# Corpus fingerprint lockstep

## Purpose

PR #32 makes corpus loading recursive and adds `.txt` support. PR #38 hashes behavior inputs for
eval freshness. The lockstep candidate makes both features use `iter_corpus_paths`, so the eval
fingerprint covers exactly the files that the loader can evaluate.

The candidate is one commit on the isolated combined base
`5a7150c2c985d11c28344ec94242c283a3b0fcca`.
It is an offline integration aid, not a merged PR #32 plus PR #38 baseline.

## Selection parity

`src/ballast/eval/fingerprint.py` imports `iter_corpus_paths` and
`resolve_strict_frontmatter` from `ballast.core.corpus`. It has no separate corpus glob or ignore
rule. Suffix matching is case-insensitive. A README name or any underscore or dot-prefixed path
component excludes a file.

| Path | Loader and hasher | Reason |
|---|---|---|
| `corpus/a.txt` | Selected | Top-level plain text |
| `corpus/nested/doc.md` | Selected | Nested Markdown |
| `corpus/nested/doc.txt` | Selected | Nested plain text |
| `corpus/upper.MD`, `corpus/upper.TXT` | Selected | Case-insensitive suffix |
| `corpus/README.md`, `corpus/readme.md` | Ignored | README filename |
| `corpus/README.txt`, `corpus/readme.txt` | Ignored | README filename |
| `corpus/_scratch.md` | Ignored | Underscore-prefixed file |
| `corpus/_sub/doc.md` | Ignored | Underscore-prefixed directory |
| `corpus/.draft/doc.md` | Ignored | Dot-prefixed directory |
| `corpus/.hidden.md` | Ignored | Dot-prefixed file |

Adding or editing a selected file changes both `behavior_fingerprint` and `corpus_only_digest`.
Adding or editing an ignored file changes neither digest and does not change the loader document
set.

## Fingerprint preimage and metadata

A shared resolver produces the repository root, corpus root, resolved `strict_frontmatter` boolean,
and `corpus_root_identity`. The default identity is the repository-relative POSIX path, normally
`corpus`. An external corpus uses its directory name as a logical label. An explicit identity must
be a non-empty relative POSIX identifier without backslashes, dot segments, or drive colons.
Absolute checkout paths never enter the preimage or metadata.

The behavior preimage is canonical JSON with this shape:

```json
{"files":[["corpus/doc.md","sha256"]],"strict_frontmatter":true}
```

Rows contain logical relative POSIX keys and SHA-256 content hashes, sorted by key. Non-corpus
inputs remain `src/ballast/**/*.py`, `src/ballast/**/*.yaml`, `eval/golden.jsonl`, and
`thresholds.yaml` when present. Corpus keys use `identity/relative-path`. Sorting, relative keys,
and canonical JSON make identical logical trees deterministic across checkout roots. Changing only
the strict mode changes the fingerprint because strict and flexible loading have different success
and provenance behavior.

`run_metadata` adds `corpus_root_identity` as a string and `strict_frontmatter` as a boolean.
`append_entry` continues to merge both at the ledger entry top level. Existing schema v2 keys and
configuration fields retain their shapes.

## Corpus-only digest

`corpus_only_digest(corpus_dir)` hashes canonical JSON rows of loader-relative POSIX paths and
SHA-256 content hashes. It covers exactly the loader-selected `.md` and `.txt` files, including
nested and uppercase-suffix files and excluding README, underscore, and dot paths.

It is distinct from `behavior_fingerprint`, which also covers source, policy, golden records,
thresholds, and resolved strict mode. After PR #32 merges, guide `input_ref.corpus_sha256` should
use `corpus_only_digest` over the actual evaluated corpus root. Item 1309 computes its pre-merge
digest separately and must re-verify parity after PR #32 and the final PR #38 interface land.

## Eval CLI wiring

`BALLAST_EVAL_CORPUS_DIR` optionally selects the corpus. `BALLAST_EVAL_STRICT_FRONTMATTER` accepts
`1`, `true`, or `yes`, and `0`, `false`, or `no`, case-insensitively. Empty or unset strict mode
uses the loader default: strict for the bundled corpus and flexible for a user corpus. Invalid
values raise `ValueError` before settings, index construction, or model client creation.

`run_cli.main()` passes the same corpus root and resolved strict boolean to `build_index`,
`chunk_corpus`, and `run_metadata`. Existing subset behavior is unchanged: subset runs never append
to the ledger.

## Reusable patch

`lockstep-only.patch` is the single-commit `git format-patch` artifact. `lockstep-only.diff` is the
plain diff from the isolated combined base and can be applied with `git apply` to a tree that
already contains PR #32 and PR #38. The maintainer sequence is to merge PR #32 through its own
gates, rebase PR #38 onto the resulting main, apply the lockstep diff, resolve drift, and rerun all
offline checks on the exact rebased head. A maintainer-authorized live eval must establish a fresh
schema v2 baseline on that head before the freshness gate is trusted or PR #38 is merged.
