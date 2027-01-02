# Contributing

External pull requests are welcome. For anything larger than a small fix, open an issue first so you
do not spend time on a change that does not fit.

## Send a pull request

1. Fork the repository and branch from `main`.
2. Set up a virtual environment and install into it. In PowerShell on Windows:

   ```powershell
   python -m venv .venv
   $env:Path = "$PWD\.venv\Scripts;$env:Path"
   python -m pip install -e ".[dev]"
   ```

   In bash on macOS or Linux, or Git Bash on Windows:

   ```bash
   python -m venv .venv
   source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate
   python -m pip install -e ".[dev]"
   ```

   The second line makes `python` mean the new environment in that terminal only. Repeat it in each
   new terminal before running the commands in this guide.

3. Make one focused change. Add a test for any behavior change, using `FakeLLMClient` or no model at
   all, so it needs no API key.
4. Run the contributor checks below.
5. Open a pull request against `main` and fill in the template.

You do not need to touch `specs/BACKLOG.md`, the backlog tool or `eval/history.jsonl`.

### Contributor checks

These pass on a fresh clone with no key and no private files, in PowerShell or bash:

```
python scripts/secret_scan.py
python scripts/leak_scan.py --builtin-only
python scripts/dep_audit.py
python -m ruff check src tests
python -m ruff format --check src tests
python -m mypy
python -m pytest
```

A normal test run checks the lockfile without requiring your installed versions to match.
To compare installed versions too, set `BALLAST_STRICT_LOCK=1` before running pytest.
`scripts/local_ci.py` enables this check for its pytest step.

To run all the contributor checks with one command, use:

```bash
python scripts/local_ci.py --contributor
```

Contributor mode (`--contributor`) prints every check it relaxes or skips: the leak scan runs with
`--builtin-only` (private `.leak_scan_terms` patterns skipped), pytest does not require
`BALLAST_STRICT_LOCK=1`, and the eval gate is skipped because it checks a paid baseline ledger and
private terms are not on contributor machines. Only the four historical pre-v2 rows in
`eval/history.jsonl` expire after a few commits (more than 3 commits behind HEAD). New schema v2
rows expire on content, not commit count: their recorded behavior fingerprint and
answer-affecting settings and resolved models must match the current checkout (code, corpus,
policy, golden and label files, and thresholds). Contributors never need to refresh the paid
baseline. It passes on a fresh clone without the private terms file.

Do not expect `python scripts/local_ci.py` to pass on your clone. Its leak scan needs a private
terms file, and its strict pytest step fails after a normal install because its package versions
differ from `requirements.lock`. The maintainer runs these checks separately and never runs outside
code in a folder that holds the private terms file.

### Review and merge

1. A read-only, secretless GitHub Actions workflow runs `python scripts/local_ci.py --contributor`
   automatically on every pull request (no private terms file, no paid evaluation and no secrets).
   Checks do not run while a pull request has a merge conflict; once resolved, note that
   outside contributors may have to wait for a maintainer to approve a run before checks start.
   The maintainer still reads the whole diff before running any of it locally, in a separate clone
   that holds no credentials.
2. The maintainer runs the private leak scan, the full tests with `BALLAST_STRICT_LOCK=1` and the
   versions in `requirements.lock`, and a live model evaluation if the change needs one (see "When a
   live evaluation is needed"). You never need to pay for one. `PUBLISHING.md` has the safe steps for
   each, under "Review an outside pull request".
3. Requested changes go on the pull request. There is no promised response time.
4. An accepted pull request is squash-merged into `main` on GitHub. You are the author of that
   commit, and co-authors keep their `Co-authored-by` lines. To keep your email address private, turn
   on GitHub's private email setting before you commit.
5. `main` is the source of truth and does not accept force pushes, so later updates go on top of your
   commit.

By opening a pull request you agree that your contribution is released under the repository's MIT
license (see `LICENSE`).

## When a live evaluation is needed

A live evaluation (`make eval`, or `python -m ballast.eval.run_cli`) calls paid models. The maintainer
runs it:

- before a release, and
- for any change that can affect answers: prompts, models, retrieval, the corpus, guardrails,
  thresholds or evaluation code.

For any other change, the maintainer may accept a stale ledger entry by setting
`BALLAST_EVAL_GATE_ALLOW_STALE=1`. The pull request must then say why the change cannot affect
answers. If you are not sure, say so, and treat it as a change that can.

An evaluation of an outside pull request runs that code with an API key. Follow step 4 of "Review an
outside pull request" in `PUBLISHING.md`, and never use your normal key or AWS login.

The setting only waives staleness (commit age for the four historical rows, or fingerprint mismatch
for schema v2 rows) of the newest matching-provider entry. It never waives metric thresholds,
precision floors, regressions, schema version, metric completeness, settings or model match, or
provider attribution checks. On `main` right after a merge without a new paid baseline, the existing
historical row fails its context precision floor and regression even with the stale setting set.
The metric thresholds in `thresholds.yaml` still apply. The gate's own message calls the setting
"docs-only"; the rule here is the current one.

## Maintainer workflow

Public `main` is the source of truth. Maintainer changes use the same route as everyone else's: a
topic branch from `origin/main`, a pull request, then a squash merge. `PUBLISHING.md` covers pushing
and releases.

An older local `master` branch, with its own separate history, still holds work that is not on
`main`. That work moves over in ordinary pull requests, and `master` is retired once all of it has
moved. This has not happened yet. Until then, do not start new work on `master` and never push or
merge it.

Planned work is in `specs/BACKLOG.md`. The governing design is `specs/DESIGN.md` (stack and
non-goals; do not relitigate them per item), and the decision records are in `adr/index.md`. For each
backlog item:

1. **Branch**: `git fetch origin`, then `git switch --no-track -c <topic> origin/main`.
2. **Pick** the next ready item:
   `python specs/_shared/tooling/backlog.py next` (prints `NONE` when the queue is drained).
3. **Claim** it: `python specs/_shared/tooling/backlog.py start <ID>` (open -> in-progress).
4. **Implement** scoped strictly to the item's `accept`, following the existing patterns: protocols
   in `src/ballast/core/`, hooks in `src/ballast/gateway/`, nodes in
   `src/ballast/rag/`, metrics in `src/ballast/eval/`. All LLM calls go through
   `core.llm.LLMClient`, never the anthropic SDK directly outside `core`. Write tests with
   `FakeLLMClient` so they need no API key.
5. **Verify** with the gate below.
6. **Close** it: `python specs/_shared/tooling/backlog.py close <ID>` (sets status: done), and commit.
7. **Open a pull request** against `main`.

## The gate

`python scripts/local_ci.py` is the maintainer's gate. It runs, in order: a secret scan
(`scripts/secret_scan.py`), a leak scan (`scripts/leak_scan.py`), a dependency audit
(`scripts/dep_audit.py`), `ruff check`, `ruff format --check`, `mypy`, `pytest`, and the eval gate
(`python -m ballast.eval.gate`). Run it in an environment built from `requirements.lock`, with the
private `.leak_scan_terms` file in place. Use it only on your own changes, never on an outside pull
request.

The eval gate checks the newest attributable `eval/history.jsonl` row for the requested provider
(and fails on any later row with unreadable provider metadata, on an empty ledger, and on rows
missing readable provider metadata outside the four documented historical rows). Only the four
historical pre-v2 rows use the commit-ancestry rule: more than 3 commits behind HEAD, or recorded at
a commit that is not in this history, is stale. New schema v2 rows use content freshness instead:
their behavior fingerprint (source, prompts, corpus selection, policy, golden and judge label
files, thresholds, answer-affecting settings, and resolved models) must match the current checkout,
and commits behind HEAD are informational only. A schema v2 row also fails if `answer_settings`,
`models`, `schema_version` (must be integer 2), or any required metric is missing or differs, or if
any of the 17 required metrics is non-finite (including citation metrics on an all-refused run).
The stale setting above waives fingerprint staleness only, never those checks. Squash merging or
editing hashed files changes fingerprinted content, so a qualifying full evaluation is recorded on
the final merged content in its own pull request.

The line-length limit is 100. Fix lint with `python -m ruff format src tests` and
`python -m ruff check --fix src tests`. The same surface is available through the Makefile; run
`make help` to list every target.

## Definition of done (every backlog item)

1. Code plus unit tests; `python scripts/local_ci.py` prints `local-ci PASSED`, or the pull request
   names each failing step and its cause.
2. No em dashes in code, comments, docs, or output (project style rule).
3. No private finance data anywhere; public methodology corpus only (see `specs/DESIGN.md` non-goals
   and `adr/0005-public-methodology-corpus.md`).
4. All LLM calls go through `core.llm.LLMClient`; never the anthropic SDK directly outside `core`.
5. No external API failure collapses to a silent zero; use a tri-state result (ok / stale / failed).
6. The commit message names the item id and a one-line summary.

## Guardrails

- One backlog item per pull request.
- An automated loop may commit to a topic branch. Pushing, merging and releasing are separate,
  deliberate steps (`PUBLISHING.md`), and a local pre-push hook guards the push.
- If an item's `accept` cannot be met without a product decision, do the smallest honest thing (often
  an investigate or propose note), run `python specs/_shared/tooling/backlog.py block <ID> "<why>"`,
  and stop rather than guessing.
