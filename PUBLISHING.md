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

## Push a change

1. Start from the current public branch: `git fetch origin`, then
   `git switch --no-track -c <topic> origin/main`.
2. Make the change and run the gate in `CONTRIBUTING.md`. Follow its rule on when a live evaluation is
   needed.
3. Push the branch: `git push origin <topic>`.
4. Open a pull request against `main`. Name any gate step that fails and its cause. If you used the
   stale-ledger setting, say why the change cannot affect answers.
5. After review, squash-merge on GitHub. The pull request's author stays the author of the commit.

If `main` moves while you work, rebase the topic branch onto `origin/main` and push it again.

### What the pre-push hook checks

`.githooks/pre-push` allows a push only when all of these hold:

- The target is a branch other than `main`. Tags and deletions are refused.
- The branch descends from `origin/main` and brings in no unrelated history.
- Every new commit uses a GitHub noreply address for both author and committer.
- Every new commit passes the leak scan, including its message. A leak that a later commit removed
  still counts, because the push would publish both commits.

The hook runs the leak scanner from `origin/main`, so a branch cannot weaken its own check. Two limits
matter: Git runs the hook from the branch you have checked out, so push only from a branch that
contains it, and `git fetch` first so that `origin/main` is current.

## Review an outside pull request

There is no CI, so checking a pull request means running someone else's code on your machine.

1. Read the whole diff first, especially `scripts/`, `tests/`, `pyproject.toml`, `.githooks/` and
   `.github/workflows/`.
2. Run the checks in a separate clone with no credentials and no `.leak_scan_terms`. A clone is not a
   sandbox: for code from someone you do not know, use a container, a virtual machine or a separate
   user account.
3. Run the private leak scan in a second clone where you never run the pull request's code:
   1. Check out the pull request.
   2. Run `git checkout origin/main -- scripts/leak_scan.py`, so the trusted scanner reads the terms.
   3. Copy in `.leak_scan_terms` and run `python -I scripts/leak_scan.py`.
   4. Delete the clone.

   The script scans the folder it sits in. Run from a `main` checkout, it would scan `main`, not the
   pull request. If the pull request changes `scripts/leak_scan.py`, read that file by hand.

## What must stay out

- The `proposals/` directory and `.leak_scan_terms` are git-ignored on purpose. Keep them local.
- `LICENSE` covers the code. Corpus documents carry their own provenance and license frontmatter
  (federal public-domain sources, plus the author's own methodology notes).

## Before a release

1. Run a live evaluation and record it in `eval/history.jsonl` through a pull request.
2. Run the full gate on `main`. It must print `local-ci PASSED`.
3. Read through the whole tree once more for anything that should not be public.
