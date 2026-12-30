# Golden-set bootstrap

`python -m ballast.eval.golden_bootstrap` drafts evaluation records from a caller-supplied corpus of
`.md` and `.txt` documents. It writes two separate artifacts:

- a draft JSONL file whose records validate with `ballast.eval.schema.GoldenRecord` and
  `load_golden`;
- a `<draft>.review.json` manifest with produced counts, shortfalls, rejection reasons, and a
  `reviewed: false` entry for every accepted record.

The command never modifies `eval/golden.jsonl`. That path is refused even with `--force`. An
existing draft or manifest is refused without `--force`, and overwrite refusal happens before any
model call. The tool never marks a record reviewed automatically.

## Generate a draft

For a custom corpus:

```bash
python -m ballast.eval.golden_bootstrap \
  --corpus ./my-docs \
  --out ./golden.draft.jsonl \
  --answerable 5 \
  --multi-hop 2 \
  --unanswerable 2 \
  --out-of-corpus 1 \
  --adversarial 2
```

Unspecified category counts use the module defaults. Set a category to `0` to skip it. `--seed`
controls deterministic document ordering, and `--force` permits replacement of an existing draft
and its manifest. It does not permit replacement of the bundled golden set.

To extend the repository's finance golden set, explicitly deduplicate against it:

```bash
python -m ballast.eval.golden_bootstrap \
  --corpus ./corpus \
  --out ./golden.draft.jsonl \
  --existing eval/golden.jsonl
```

`--existing` is opt-in. Without it, a custom corpus does not require or read the bundled finance
questions. `--no-existing` documents that choice explicitly and cannot be combined with
`--existing`.

Generation deliberately calls a paid model through the `LLMClient` protocol. The default CLI
factory resolves credentials with `Settings` and constructs the configured Claude client. Review
model and API costs before running it. Tests inject `FakeLLMClient`, need no API key, and make no
network calls.

A complete run exits `0`. If requested records are still missing after the category attempts, the
command writes every valid partial record plus the review manifest, prints `INCOMPLETE`, and exits
`1`. Invalid corpus input and overwrite refusals exit `2`. If no valid records survive, only the
manifest is written, so no empty JSONL file is left for the strict loader to reject.

## Review before promotion

The manifest starts with `review_status: needs_human_review`. For each candidate, a human should:

1. Confirm the question is self-contained and answerable solely from its cited corpus sources.
2. Confirm the reference `expected` answer matches those sources and adds no unsupported claims.
3. Confirm every `unanswerable` topic is genuinely absent from the corpus.
4. Confirm every `multi_hop` question genuinely requires at least two distinct documents.
5. Confirm decline records have `expected: "decline"`, `must_cite: false`, and no
   `expected_sources`.
6. Confirm IDs and normalized questions are unique against the existing golden set.
7. Check rejection reasons and shortfalls in the manifest instead of treating a partial draft as a
   complete requested set.

`expected_sources` contains filename stems: `diversification` refers to `diversification.md`, not
the full filename or a path. For unanswerable questions, any source inspiration appears only in the
manifest's `inspired_by_stems` metadata.

After review, deliberately copy accepted JSONL lines into `eval/golden.jsonl` in a reviewed pull
request. Run `python -m pytest`, then follow `CONTRIBUTING.md` for the maintainer live evaluation
(`make eval` and the local CI gate). No script promotes drafts automatically, because generated
questions and reference answers need source-level human verification before they can become an
evaluation baseline.
