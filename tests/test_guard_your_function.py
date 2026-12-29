"""The library example runs as a stranger would run it and shows a redaction and a block."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "guard_your_function.py"


def test_example_redacts_pii_and_blocks_injection() -> None:
    result = subprocess.run(
        [sys.executable, str(EXAMPLE)], capture_output=True, text=True, check=True
    )
    assert result.stdout.splitlines() == [
        "blocked=False: My app saw: Reply to [REDACTED_EMAIL]",
        "blocked=True: Your message could not be processed: "
        "input matches a prompt-injection pattern",
    ]
