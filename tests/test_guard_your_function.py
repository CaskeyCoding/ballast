"""The library example runs as a stranger would run it and shows a redaction and a block."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "guard_your_function.py"


def test_example_redacts_pii_and_blocks_injection() -> None:
    result = subprocess.run(
        [sys.executable, str(EXAMPLE)], capture_output=True, text=True, check=True
    )
    assert result.stdout.splitlines() == [
        "blocked=False: My app saw: Reply to [REDACTED_EMAIL]",
        "blocked=True: Your message could not be processed: "
        "input matches a prompt-injection pattern",
    ]


def test_readme_opens_with_the_example_and_its_real_output() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    code = EXAMPLE.read_text(encoding="utf-8").strip()
    output = subprocess.run(
        [sys.executable, str(EXAMPLE)], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert f"```python\n{code}\n```" in readme
    assert f"```text\n{output}\n```" in readme
    assert readme.index(code) < readme.index("## Architecture")
