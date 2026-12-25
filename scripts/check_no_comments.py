#!/usr/bin/env python3

import ast
import io
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".git", ".venv", "__pycache__", "runs"}


def comment_lines(source: str) -> list[int]:
    docstrings = {
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
    }
    comments = {
        token.start[0]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT and not (token.start[0] == 1 and token.string.startswith("#!"))
    }
    return sorted(docstrings | comments)


def main() -> None:
    files = [p for p in sorted(ROOT.rglob("*.py")) if not SKIP & set(p.relative_to(ROOT).parts)]
    found = [f"{p.relative_to(ROOT)}:{line}: comment" for p in files for line in comment_lines(p.read_text())]
    if found:
        sys.exit("\n".join(found))
    print(f"ok: {len(files)} files without comments")


if __name__ == "__main__":
    main()
