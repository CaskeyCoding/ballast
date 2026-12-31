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

Contributor mode prints every check it relaxes or skips: the leak scan runs with
`--builtin-only` (private `.leak_scan_terms` patterns skipped), pytest does not require
`BALLAST_STRICT_LOCK=1`, and the eval gate is skipped because it checks a paid evaluation. That
evaluation goes out of date after a few commits, and contributors never need to refresh it. It
passes on a fresh clone without the private terms file.

Do not expect `python scripts/local_ci.py` to pass on your clone. Its leak scan needs a private
terms file, and its strict pytest step fails after a normal install because its package versions
differ from `requirements.lock`. The maintainer runs these checks separately and never runs outside
code in a folder that holds the private terms file.

### Review and merge

1. The maintainer reads the whole diff before running any of it, then runs the checks in a separate
   clone that holds no credentials. This repository has no GitHub Actions workflow, so do not expect
   automatic checks on your pull request.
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
outside pull request" in `PUBLISHING.md`, and never use your normal key or AWS logù¥¸¸()Q¡”Í•ÑÑ¥¹œ½¹±äİ…¥Ù•ÌÑ¡”…”½˜Ñ¡”¹•İ•ÍĞ•Ù…°½¡¥ÍÑ½Éä¹©Í½¹±€•¹ÑÉä¸Q¡”µ•ÑÉ¥ŒÑ¡É•Í¡½±‘Ì¥¸)Ñ¡É•Í¡½±‘Ì¹å…µ±€ÍÑ¥±°…ÁÁ±ä¸Q¡”…Ñ”Ì½İ¸µ•ÍÍ…”…±±ÌÑ¡”Í•ÑÑ¥¹œ€‰‘½Ìµ½¹±äˆìÑ¡”ÉÕ±”¡•É”¥Ì)Ñ¡”ÕÉÉ•¹Ğ½¹”¸((ŒŒ5…¥¹Ñ…¥¹•Èİ½É­™±½Ü()AÕ‰±¥Œµ…¥¹€¥ÌÑ¡”Í½ÕÉ”½˜ÑÉÕÑ ¸5…¥¹Ñ…¥¹•È¡…¹•ÌÕÍ”Ñ¡”Í…µ”É½ÕÑ”…Ì•Ù•Éå½¹”•±Í”Ìè„)Ñ½Á¥Œ‰É…¹ ™É½´½É¥¥¸½µ…¥¹€°„ÁÕ±°É•ÅÕ•ÍĞ°Ñ¡•¸„ÍÅÕ…Í µ•É”¸AU	1%M!%9¹µ‘€½Ù•ÉÌÁÕÍ¡¥¹œ)…¹É•±•…Í•Ì¸()¸½±‘•È±½…°µ…ÍÑ•É€‰É…¹ °İ¥Ñ ¥ÑÌ½İ¸Í•Á…É…Ñ”¡¥ÍÑ½Éä°ÍÑ¥±°¡½±‘Ìİ½É¬Ñ¡…Ğ¥Ì¹½Ğ½¸)µ…¥¹€¸Q¡…Ğİ½É¬µ½Ù•Ì½Ù•È¥¸½É‘¥¹…ÉäÁÕ±°É•ÅÕ•ÍÑÌ°…¹µ…ÍÑ•É€¥ÌÉ•Ñ¥É•½¹”…±°½˜¥Ğ¡…Ì)µ½Ù•¸Q¡¥Ì¡…Ì¹½Ğ¡…ÁÁ•¹•å•Ğ¸U¹Ñ¥°Ñ¡•¸°‘¼¹½ĞÍÑ…ÉĞ¹•Üİ½É¬½¸µ…ÍÑ•É€…¹¹•Ù•ÈÁÕÍ ½È)µ•É”¥Ğ¸()A±…¹¹•İ½É¬¥Ì¥¸ÍÁ•Ì½	-1=¹µ‘€¸Q¡”½Ù•É¹¥¹œ‘•Í¥¸¥ÌÍÁ•Ì½M%8¹µ‘€€¡ÍÑ…¬…¹)¹½¸µ½…±Ìì‘¼¹½ĞÉ•±¥Ñ¥…Ñ”Ñ¡•´Á•È¥Ñ•´¤°…¹Ñ¡”‘•¥Í¥½¸É•½É‘Ì…É”¥¸…‘È½¥¹‘•à¹µ‘€¸½È•… )‰…­±½œ¥Ñ•´è((Ä¸€¨©	É…¹ ¨¨è¥Ğ™•Ñ ½É¥¥¹€°Ñ¡•¸¥ĞÍİ¥Ñ €´µ¹¼µÑÉ…¬€µŒ€ñÑ½Á¥Œø½É¥¥¸½µ…¥¹€¸(È¸€¨©A¥¬¨¨Ñ¡”¹•áĞÉ•…‘ä¥Ñ•´è(€€ÁåÑ¡½¸ÍÁ•Ì½}Í¡…É•½Ñ½½±¥¹œ½‰…­±½œ¹Áä¹•áÑ€€¡ÁÉ¥¹ÑÌ9=9€İ¡•¸Ñ¡”ÅÕ•Õ”¥Ì‘É…¥¹•¤¸(Ì¸€¨©±…¥´¨¨¥ĞèÁåÑ¡½¸ÍÁ•Ì½}Í¡…É•½Ñ½½±¥¹œ½‰…­±½œ¹ÁäÍÑ…ÉĞ€ñ%ù€€¡½Á•¸€´ø¥¸µÁÉ½É•ÍÌ¤¸(Ğ¸€¨©%µÁ±•µ•¹Ğ¨¨Í½Á•ÍÑÉ¥Ñ±äÑ¼Ñ¡”¥Ñ•´Ì…•ÁÑ€°™½±±½İ¥¹œÑ¡”•á¥ÍÑ¥¹œÁ…ÑÑ•É¹ÌèÁÉ½Ñ½½±Ì(€€¥¸ÍÉŒ½‰…±±…ÍĞ½½É”½€°¡½½­Ì¥¸ÍÉŒ½‰…±±…ÍĞ½…Ñ•İ…ä½€°¹½‘•Ì¥¸(€€ÍÉŒ½‰…±±…ÍĞ½É…œ½€°µ•ÑÉ¥Ì¥¸ÍÉŒ½‰…±±…ÍĞ½•Ù…°½€¸±°114…±±Ì¼Ñ¡É½Õ (€€½É”¹±±´¹115±¥•¹Ñ€°¹•Ù•ÈÑ¡”…¹Ñ¡É½Á¥ŒM,‘¥É•Ñ±ä½ÕÑÍ¥‘”½É•€¸]É¥Ñ”Ñ•ÍÑÌİ¥Ñ (€€…­•115±¥•¹Ñ€Í¼Ñ¡•ä¹••¹¼A$­•ä¸(Ô¸€¨©Y•É¥™ä¨¨İ¥Ñ Ñ¡”…Ñ”‰•±½Ü¸(Ø¸€¨©±½Í”¨¨¥ĞèÁåÑ¡½¸ÍÁ•Ì½}Í¡…É•½Ñ½½±¥¹œ½‰…­±½œ¹Áä±½Í”€ñ%ù€€¡Í•ÑÌÍÑ…ÑÕÌè‘½¹”¤°…¹½µµ¥Ğ¸(Ü¸€¨©=Á•¸„ÁÕ±°É•ÅÕ•ÍĞ¨¨……¥¹ÍĞµ…¥¹€¸((ŒŒQ¡”…Ñ”()ÁåÑ¡½¸ÍÉ¥ÁÑÌ½±½…±}¤¹Áå€¥ÌÑ¡”µ…¥¹Ñ…¥¹•ÈÌ…Ñ”¸%ĞÉÕ¹Ì°¥¸½É‘•Èè„Í•É•ĞÍ…¸(¡ÍÉ¥ÁÑÌ½Í•É•Ñ}Í…¸¹Áå€¤°„±•…¬Í…¸€¡ÍÉ¥ÁÑÌ½±•…­}Í…¸¹Áå€¤°„‘•Á•¹‘•¹ä…Õ‘¥Ğ(¡ÍÉ¥ÁÑÌ½‘•Á}…Õ‘¥Ğ¹Áå€¤°ÉÕ™˜¡•­€°ÉÕ™˜™½Éµ…Ğ€´µ¡•­€°µåÁå€°ÁåÑ•ÍÑ€°…¹Ñ¡”•Ù…°…Ñ”(¡ÁåÑ¡½¸€µ´‰…±±…ÍĞ¹•Ù…°¹…Ñ•€¤¸IÕ¸¥Ğ¥¸…¸•¹Ù¥É½¹µ•¹Ğ‰Õ¥±Ğ™É½´É•ÅÕ¥É•µ•¹ÑÌ¹±½­€°İ¥Ñ Ñ¡”)ÁÉ¥Ù…Ñ”€¹±•…­}Í…¹}Ñ•ÉµÍ€™¥±”¥¸Á±…”¸UÍ”¥Ğ½¹±ä½¸å½ÕÈ½İ¸¡…¹•Ì°¹•Ù•È½¸…¸½ÕÑÍ¥‘”ÁÕ±°)É•ÅÕ•ÍĞ¸()Q¡”•Ù…°…Ñ”…±Í¼™…¥±Ìİ¡•¸Ñ¡”¹•İ•ÍĞ•Ù…°½¡¥ÍÑ½Éä¹©Í½¹±€•¹ÑÉä¥ÌÍÑ…±”èµ½É”Ñ¡…¸€Ì½µµ¥ÑÌ)‰•¡¥¹!°½ÈÉ•½É‘•…Ğ„½µµ¥ĞÑ¡…Ğ¥Ì¹½Ğ¥¸Ñ¡¥Ì¡¥ÍÑ½Éä¸Q¡”ÍÑ…±”Í•ÑÑ¥¹œ…‰½Ù”İ…¥Ù•Ì)Ñ¡¥Ìİ¡•¸¥Ğ…ÁÁ±¥•Ì¸Ù•Éä½µµ¥Ğ½¸µ…¥¹€½Õ¹ÑÌ°¥¹±Õ‘¥¹œÑ¡”½¹”Ñ¡…ĞÉ•½É‘ÌÑ¡”•¹ÑÉä°Í¼)Ñ¡”•¹ÑÉä½•ÌÍÑ…±”……¥¸…™Ñ•È„™•Üµ•É•Ì¸MÅÕ…Í µ•É¥¹œ¥Ù•Ì„¡…¹”„¹•Ü½µµ¥Ğ%°Í¼)É•½É…¸•Ù…±Õ…Ñ¥½¸…™Ñ•ÈÑ¡”µ•É”°¥¸¥ÑÌ½İ¸ÁÕ±°É•ÅÕ•ÍĞ¸()Q¡”±¥¹”µ±•¹Ñ ±¥µ¥Ğ¥Ì€ÄÀÀ¸¥à±¥¹Ğİ¥Ñ ÁåÑ¡½¸€µ´ÉÕ™˜™½Éµ…ĞÍÉŒÑ•ÍÑÍ€…¹)ÁåÑ¡½¸€µ´ÉÕ™˜¡•¬€´µ™¥àÍÉŒÑ•ÍÑÍ€¸Q¡”Í…µ”ÍÕÉ™…”¥Ì…Ù…¥±…‰±”Ñ¡É½Õ Ñ¡”5…­•™¥±”ìÉÕ¸)µ…­”¡•±Á€Ñ¼±¥ÍĞ•Ù•ÉäÑ…É•Ğ¸((ŒŒ•™¥¹¥Ñ¥½¸½˜‘½¹”€¡•Ù•Éä‰…­±½œ¥Ñ•´¤((Ä¸½‘”Á±ÕÌÕ¹¥ĞÑ•ÍÑÌìÁåÑ¡½¸ÍÉ¥ÁÑÌ½±½…±}¤¹Áå€ÁÉ¥¹ÑÌ±½…°µ¤AMM€°½ÈÑ¡”ÁÕ±°É•ÅÕ•ÍĞ(€€¹…µ•Ì•… ™…¥±¥¹œÍÑ•À…¹¥ÑÌ…ÕÍ”¸(È¸9¼•´‘…Í¡•Ì¥¸½‘”°½µµ•¹ÑÌ°‘½Ì°½È½ÕÑÁÕĞ€¡ÁÉ½©•ĞÍÑå±”ÉÕ±”¤¸(Ì¸9¼ÁÉ¥Ù…Ñ”™¥¹…¹”‘…Ñ„…¹åİ¡•É”ìÁÕ‰±¥Œµ•Ñ¡½‘½±½ä½ÉÁÕÌ½¹±ä€¡Í•”ÍÁ•Ì½M%8¹µ‘€¹½¸µ½…±Ì(€€…¹…‘È¼ÀÀÀÔµÁÕ‰±¥Œµµ•Ñ¡½‘½±½äµ½ÉÁÕÌ¹µ‘€¤¸(Ğ¸±°114…±±Ì¼Ñ¡É½Õ ½É”¹±±´¹115±¥•¹Ñ€ì¹•Ù•ÈÑ¡”…¹Ñ¡É½Á¥ŒM,‘¥É•Ñ±ä½ÕÑÍ¥‘”½É•€¸(Ô¸9¼•áÑ•É¹…°A$™…¥±ÕÉ”½±±…ÁÍ•ÌÑ¼„Í¥±•¹Ğé•É¼ìÕÍ”„ÑÉ¤µÍÑ…Ñ”É•ÍÕ±Ğ€¡½¬€¼ÍÑ…±”€¼™…¥±•¤¸(Ø¸Q¡”½µµ¥Ğµ•ÍÍ…”¹…µ•ÌÑ¡”¥Ñ•´¥…¹„½¹”µ±¥¹”ÍÕµµ…Éä¸((ŒŒÕ…É‘É…¥±Ì((´=¹”‰…­±½œ¥Ñ•´Á•ÈÁÕ±°É•ÅÕ•ÍĞ¸(´¸…ÕÑ½µ…Ñ•±½½Àµ…ä½µµ¥ĞÑ¼„Ñ½Á¥Œ‰É…¹ ¸AÕÍ¡¥¹œ°µ•É¥¹œ…¹É•±•…Í¥¹œ…É”Í•Á…É…Ñ”°(€‘•±¥‰•É…Ñ”ÍÑ•ÁÌ€¡AU	1%M!%9¹µ‘€¤°…¹„±½…°ÁÉ”µÁÕÍ ¡½½¬Õ…É‘ÌÑ¡”ÁÕÍ ¸(´%˜…¸¥Ñ•´Ì…•ÁÑ€…¹¹½Ğ‰”µ•Ğİ¥Ñ¡½ÕĞ„ÁÉ½‘ÕĞ‘•¥Í¥½¸°‘¼Ñ¡”Íµ…±±•ÍĞ¡½¹•ÍĞÑ¡¥¹œ€¡½™Ñ•¸(€…¸¥¹Ù•ÍÑ¥…Ñ”½ÈÁÉ½Á½Í”¹½Ñ”¤°ÉÕ¸ÁåÑ¡½¸ÍÁ•Ì½}Í¡…É•½Ñ½½±¥¹œ½‰…­±½œ¹Áä‰±½¬€ñ%ø€ˆñİ¡äø‰€°(€…¹ÍÑ½ÀÉ…Ñ¡•ÈÑ¡…¸Õ•ÍÍ¥¹œ¸