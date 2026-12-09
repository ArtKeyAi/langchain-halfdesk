"""The README's and the example's code at least compiles, and the README links the docs page."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_readme_python_blocks_compile() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.S)
    assert blocks
    for block in blocks:
        # Top-level `async with` appears in snippets; wrap them so they compile.
        source = (
            block
            if "async def" in block
            else "async def _snippet():\n" + "".join(f"    {line}\n" for line in block.splitlines())
        )
        compile(source, "README.md", "exec")


def test_example_compiles() -> None:
    path = ROOT / "examples" / "books_agent.py"
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_readme_points_at_the_halfdesk_docs_page() -> None:
    assert "https://halfdesk.io/docs/integrations/langchain" in (ROOT / "README.md").read_text(
        encoding="utf-8"
    )
