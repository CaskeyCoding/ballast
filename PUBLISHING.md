# Publishing this repo

Public `main` at https://github.com/CaskeyCoding/ballast is the source of truth. It changes only
through pull requests, and its history is never rewritten.

An older local `master` branch has its own separate history, including private working history, and
still holds work that is not on `main`. That work moves over in ordinary pull requests, and `master`
is retired once all of it has moved. This has not happened yet. **Never push `master`, and never merge
it into a branch you will push.** To move a change, copy its content onto a topic branch and commit it
there.

## Set up a clone for pushing

Do this once per clone:

```
git config core.hooksPath .githooks
git config user.name CaskeyCoding
git config user.email 10975324+CaskeyCoding@users.noreply.github.com
```

If `git config core.hooksPath` already prints a path, another tool manages this clone's hooks. Skip the
first line, and check that the tool still calls `.githooks/pre-push`.

Use your own GitHub noreply address if you are not the owner. The clone also needs the private
`.leak_scan_terms` file in its root. That file is git-ignored; never commit it. A linked worktree uses
the main checkout's copy.

Never check out an outside contributor's branch in this clone. Git would run any hooks the branch
carries, and they could read the terms file. Use the separate clones described below.

## Push a change

1. Start from the current public branch: `git fetch origin`, then
   `git switch --no-track -c <topic> origin/main`.
2. Make the change and run the gate in `CONTRIBUTING.md`. Follow its rule on when a live evaluation is
   needed.
3. Push the branch: `git push origin <topic>`.
4. Open a pull request against `main`. Name any gate step that fails and its cause. If you used the
   stale-ledger setting, say why the change cannot affect answers.
5. After review, squash-merge on GitHub. The pull request's author stays the author of the commit.
   For your own pull request, GitHub may fill in a different address from the one on your commits:
   choose your noreply address as the author email in the merge box, or turn on GitHub's "Keep my
   email addresses private" setting first.
6. Check the result: `git fetch origin`, then `git log -1 --format="%an <%ae>" origin/main`.

If `main` moves while you work, rebase the topic branch onto `origin/main`. If you had already pushed
it, use `git push --force-with-lease origin <topic>`.

### What the pre-push hook checks

`.githooks/pre-push` refuses a push when it finds any of these:

- The target is `main`, a tag or a deletion.
- The branch does not descend from `origin/main`, or it brings in unrelated history.
- A new commit has an author or committer address that is not a GitHub noreply address.
- A new commit fails the leak scan, which covers its text files, message and author names. A leak
  that a later commit removed still counts, because the push would publish both commits.

The hook runs the leak scanner from `origin/main`, so a branch cannot weaken its own check. Run
`git fetch` first so that `origin/main` is current.

The hook catches mistakes. It does not prove a branch is clean, so still read what you push. Known
gaps:

- Git runs the hook from the branch you have checked out. If that branch has no `.githooks/`, nothing
  is checked.
- The scan does not look at file names, branch names, binary files, text that is not UTF-8 (such as
  UTF-16), or files marked `export-ignore` in `.gitattributes`.
- A file whose name has non-ASCII characters stops the push on Windows, and may be skipped without a
  warning on Linux.

## Review an outside pull request

There is no CI, so checking a pull request means running someone else's code on your machine.

1. Read the whole diff first, especially `scripts/`, `tests/`, `pyproject.toml`, `.githooks/` and
   `.github/workflows/`. Do not run a pull request that adds a program or other binary file you cannot
   read. A workflow file added by a pull request may run on GitHub, for a returning contributor
   without your approval.
2. Run the checks in a separate clone with no credentials and no `.leak_scan_terms`. A clone is not a
   sandbox: for code from someone you do not know, use a container, a virtual machine or a separate
   user account.
3. Run the private leak scan on a second clone where you never run the pull request's code. Start in a
   new empty folder and stay in it: do not `cd` into the clone. On Windows, a scanner started inside
   the clone can run a `git.exe` that the pull request planted there.

   In PowerShell, first run:

   ```powershell
   $env:NoDefaultCurrentDirectoryInExePath = "1"
   ```

   In bash, including Git Bash, first run:

   ```bash
   export NoDefaultCurrentDirectoryInExePath=1
   ```

   Then, in either shell:

   ```
   git clone https://github.com/CaskeyCoding/ballast pr-scan
   git -C pr-scan fetch origin pull/<number>/head
   git -C pr-scan checkout --detach FETCH_HEAD
   git -C pr-scan checkout origin/main -- scripts/leak_scan.py
   cp <your clone>/.leak_scan_terms pr-scan/
   python -I pr-scan/scripts/leak_scan.py
   ```

   Delete `pr-scan` afterwards. The fourth line restores the trusted scanner from `main`. If the pull
   request changes `scripts/leak_scan.py`, read that file by hand.
4. If the change needs a live evaluation, run it last, after you have read the diff and every other
   check passes. It runs the pull request's code with an API key, so:
   - Use the isolated environment from step 2, with no AWS login and no `.leak_scan_terms`.
   - Pass only a separate, low-limit key for the provider being tested, through `ANTHROPIC_API_KEY` or
     `OPENAI_API_KEY`. Revoke it afterwards.

Never run `scripts/local_ci.py` on an outside pull request in a folder that holds `.leak_scan_terms`.
It runs the pull request's code next to the private terms.

## What must stay out

- The `proposals/` directory and `.leak_scan_terms` are git-ignored on purpose. Keep them local.
- `LICENSE` covers the code. Corpus documents carry their own provenance and license frontmatter
  (federal public-domain sources, plus the author's own methodology notes).

## Before a release

1. Run a live evaluation and record it in `eval/history.jsonl` through a pull request.
2. Run the full gate on `main`. It must print `local-ci PASSED`.
3. Read through the whole tree once more for anything that should not be public.

## Provisional `v0.1.0` Release Candidate and `ballast-llm` PyPI Release Gate

> **Provisional release plan:** The consolidated `v0.1.0` release candidate below is
> **provisional** pending maintainer confirmation and owner approval. Consolidating into a single
> `v0.1.0` release candidate avoids duplicate paid evaluation runs. Do not create git tags
> (`v0.1.0`) or upload `ballast-llm` distributions to PyPI until candidate-specific live evaluation
> passes AND Eric explicitly approves.

### Consolidated provisional `v0.1.0` RC checklist (`ballast-llm` on PyPI)

- [x] PR #42: Claude 5.5 default models and unusable-reply rejection (merged).
- [x] PR #44: opt-in OpenAI GPT-6 provider (merged).
- [ ] PR #31: package default `ballast/gateway/policy.yaml` in wheels.
- [ ] PR #25 + index isolation: custom corpus directory support with isolated index state.
- [ ] K3.2 contributor checks + SEC-7 leak-scan documentation and enforcement.
- [ ] W1-A (#32): flexible user corpus (`.md`/`.txt`), configurable policy, and reusable `CorpusIndex`.
- [ ] W1-B (#34): retrieved-content injection defense, offline topicality, and post-rerank truncation/prefix sync.
- [ ] W1-C (#33): async gateway, concurrent independent hooks, safe streaming, opt-in provenance, and stdio MCP server.
- [ ] W2-A (#37): env-first credentials, offline preset, and caching (**held** pending verified isolated paid-runner invocation via `isolated_runner_env` and AWS OpenAI key confirmation).
- [ ] W2-B (#35): opt-in Gemini provider.
- [ ] W2-C (#36): unified `ballast` CLI, `ballast-llm` PyPI packaging, and versioned install docs.
- [ ] Wheel verification on the consolidated `v0.1.0` release candidate: `ballast_llm-*.whl` includes `ballast/cli.py`, `ballast/py.typed`, `ballast/gateway/policy.yaml`, and `ballast/mcp/server.py`, leaks no `tests/`, `eval/`, `corpus/`, or private files, and passes offline CLI (`ballast --version`, `ballast guard`, `ballast mcp --offline`) and `PolicyGuard.from_yaml()` smoke checks from a fresh install outside the checkout.
- [ ] Candidate-specific live evaluation evidence recorded for the consolidated `v0.1.0` candidate commit and gate green (`local-ci PASSED`).
- [ ] Explicit maintainer approval from Eric before tagging `v0.1.0` or uploading `ballast-llm` to PyPI.

### Mandatory release-gate rule

- **Candidate-specific live evaluation evidence is required for the `v0.1.0` release candidate**
  within existing approval and spending gates. Changes that modify quarantine, ranking, or prompt
  context (such as W1-B) are answer-affecting and **cannot** rely on prior evaluation runs from
  earlier commits.
- **Git tags (`v0.1.0`) and PyPI uploads (`ballast-llm`) remain strictly held** until
  candidate-specific live evaluation passes AND Eric explicitly approves.
