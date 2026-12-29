# Contributing

External pull requests are welcome. For anything larger than a small fix, open an issue first so you
do not spend time on a change that does not fit.

## Send a pull request

1. Fork the repository and branch from `main`.
2. Set up a virtual environment and install into it:

   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -e ".[dev]"
   ```

   On macOS or Linux, use `.venv/bin/python`. Every later `python` command in this guide means the
   Python in that environment.

3. Make one focused change. Add a test for any behavior change, using `FakeLLMClient` or no model at
   all, so it needs no API key.
4. Run the contributor checks below.
5. Open a pull request against `main` and fill in the template.

You do not need to touch `specs/BACKLOG.md`, the backlog tool or `eval/history.jsonl`.

### Contributor checks

These pass on a fresh clone with no key and no private files:

```
python scripts/secret_scan.py
python scripts/leak_scan.py --builtin-only
python scripts/dep_audit.py
python -m ruff check src tests
python -m ruff format --check src tests
python -m mypy
python -m pytest --deselect tests/test_repro_env.py::test_locked_direct_versions_match_installed
```

Do not expect `python scripts/local_ci.py` to pass on your clone. Its leak scan needs a private
terms file, its eval gate expects a ledger entry from the maintainer's own history, and the
deselected test compares your installed packages with `requirements.lock`. The maintainer covers
those three steps.

### Review and merge

1. The maintainer reads the whole diff before running any of it, then runs the checks in a separate
   clone that holds no credentials. No GitHub Actions run on your pull request.
2. The maintainer runs the private leak scan and any live model evaluation the change needs. You never
   need to pay for one.
3. Requested changes go on the pull request. There is no promised response time.
4. An accepted pull request is squash-merged into `main` on GitHub. You are the author of that
   commit, and co-authors keep their `Co-authored-by` lines. To keep your email address private, turn
   on GitHub's private email setting before you commit.
5. `main` does not accept force pushes, so later updates go on top of your commit. The rebuild recipe
   in `PUBLISHING.md` predates external pull requests and is not used on merged contributions.

By opening a pull request you agree that your contribution is released under the repository's MIT
license (see `LICENSE`).

## Maintainer workflow

The rest of this guide describes the maintainer's own backlog loop. Work is queued in
`specs/BACKLOG.md`, picked one item at a time, implemented behind a green gate, and committed to a
local `master`. The governing design is `specs/DESIGN.md` (stack and non-goals; do not relitigate
them per item). The decision records are in `adr/index.md`.

## The local loop

Each iteration does exactly one backlog item:

1. **Pick** the next ready item:
   `python specs/_shared/tooling/backlog.py next` (prints `NONE` when the queue is drained).
2. **Claim** it: `python specs/_shared/tooling/backlog.py start <ID>` (open -> in-progress).
3. **Implement** scoped strictly to the item's `accept`, following the existing patterns: protocols
   in `src/ballast/core/`, hooks in `src/ballast/gateway/`, nodes in
   `src/ballast/rag/`, metrics in `src/ballast/eval/`. All LLM calls go through
   `core.llm.LLMClient`, never the anthropic SDK directly outside `core`. Write tests with
   `FakeLLMClient` so they need no API key.
4. **Verify**: run `python scripts/local_ci.py` until it prints `local-ci PASSED`. Never commit a red
   gate.
5. **Commit** to master: `git commit -am "<type>: <ID> <summary>"`.
6. **Close** it: `python specs/_shared/tooling/backlog.py close <ID>` (sets status: done).

The loop is driven by the `/loop /llm-backlog` command, which re-invokes one iteration at a time.

## The gate

`python scripts/local_ci.py` is the merge gate. It runs, in order: a secret scan
(`scripts/secret_scan.py`), a leak scan (`scripts/leak_scan.py`), a dependency audit
(`scripts/dep_audit.py`), `ruff check`, `ruff format --check`, `mypy`, `pytest`, and the eval gate
(`python -m ballast.eval.gate`). The eval gate also fails when the newest `eval/history.jsonl`
entry is stale relative to HEAD (more than a few commits behind); refresh it with `make eval`, or
set `BALLAST_EVAL_GATE_ALLOW_STALE=1` for a docs-only change. The line-length limit is 100. Fix
lint with `python -m ruff format src tests` and `python -m ruff check --fix src tests`. The same
surface is available through the Makefile; run `make help` to list every target.

## Definition of done (every backlog item)

1. Code plus unit tests; `python scripts/local_ci.py` prints `local-ci PASSED`.
2. No em dashes in code, comments, docs, or output (project style rule).
3. No private finance data anywhere; public methodology corpus only (see `specs/DESIGN.md` non-goals
   and `adr/0005-public-methodology-corpus.md`).
4. All LLM calls go through `core.llm.LLMClient`; never the anthropic SDK directly outside `core`.
5. No external API failure collapses to a silent zero; use a tri-state result (ok / stale / failed).
6. The commit message names the item id and a one-line summary.

## Guardrails

- One item per loop iteration. Do not chain into the next.
- This loop may commit locally but must never `git push` and never deploy. Publishing the public
  snapshot is a separate, deliberate step (`PUBLISHING.md`), guarded by a local pre-push hook.
- If an item's `accept` cannot be met without a product decision, do the smallest honest thing (often
  an investigate or propose note), run `python specs/_shared/tooling/backlog.py block <ID> "<why>"`,
  and stop rather than guessing.
