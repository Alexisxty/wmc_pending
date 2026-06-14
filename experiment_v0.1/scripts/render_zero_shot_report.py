from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from run_zero_shot_label_likelihood import render_zero_shot_markdown


def main() -> None:
    render_zero_shot_markdown(ROOT)


if __name__ == "__main__":
    main()
