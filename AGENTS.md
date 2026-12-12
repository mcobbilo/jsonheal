# AGENTS.md — Workspace Engineering Rules for `jsonheal`

1. **Zero Runtime Dependencies:** Never add packages to `[project].dependencies` in `pyproject.toml` and never import third-party modules inside `src/jsonheal/`.
2. **Environment & Runner:** Always use `uv` (`uv sync --extra dev`, `uv run pytest`, `uv run ruff check .`, `uv run mypy src`, `uv build`).
3. **No Catastrophic Regexes:** Do not use recursive or unbounded regexes to parse nested structures in `src/jsonheal/lexer.py` or `src/jsonheal/parser.py`. Use explicit state machines.
4. **Strict Typing:** All functions, methods, and state containers in `src/jsonheal/` must carry full Python 3.10+ type annotations (`X | Y`, `list[Any]`, `dict[str, Any]`) and pass `uv run mypy src` under `strict = true`.
5. **Test-First Discipline:** Every bug fix or edge-case heuristic must have a corresponding regression test in `tests/`.
