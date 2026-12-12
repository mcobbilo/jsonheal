# `jsonheal` v0.1.0 — Architectural Specification

## 1. Mission & Non-Negotiable Invariants

`jsonheal` is a zero-dependency, schema-aware streaming JSON repair library for Python 3.10–3.14 designed for malformed Large Language Model (LLM) outputs.

1. **Strictly Zero Runtime Dependencies:** `dependencies = []` in `pyproject.toml`. Uses only the Python 3.10+ standard library. Supports Pydantic v2 models strictly via duck-typing (`model_json_schema`, `model_validate`) without importing `pydantic`.
2. **Amortized Linear-Time State Machine ($\mathcal{O}(N)$):** No backtracking regexes over full payloads. Uses an explicit character-by-character state machine with resumable cursor checkpoints so streaming runs in $\mathcal{O}(|\text{chunk}|)$ amortized work per chunk.
3. **Deterministic Total Function:** Identical inputs and options always produce identical outputs. Never raises `json.JSONDecodeError`. Only raises `RepairError` when `strict=True` and no recoverable JSON value exists.
4. **Streaming Consistency Invariant:** Feeding any string 1 character at a time (or in arbitrary chunks) into `StreamRepairer.feed()` returns a valid, isolated Python snapshot at every step once the root container opens, and `StreamRepairer.finalize()` equals `repair()` on the full string.
5. **PEP 561 Typed & Modern Packaging:** Ships `py.typed`, passes `mypy --strict` and `ruff check`, and conforms to PEP 639 SPDX license metadata.

## 2. Public API

- `repair(raw, schema=None, *, coerce_types=True, fill_defaults=True, strip_extra_fields=False, normalize_keys=True, return_instance=False, strict=False) -> Any`
- `repair_to_json(raw, schema=None, *, coerce_types=True, fill_defaults=True, strip_extra_fields=False, normalize_keys=True, indent=None, ensure_ascii=False, strict=False) -> str`
- `StreamRepairer(schema=None, *, coerce_types=True, fill_defaults=False, strip_extra_fields=False, normalize_keys=True, return_instance=False, strict=False)`
  - `.buffer -> str`
  - `.feed(chunk: str) -> Any | None`
  - `.finalize(*, fill_defaults: bool = True) -> Any`
  - `.reset() -> None`
- `RepairError(ValueError)`

## 3. Lexer & Incremental Parser Design

- **Smart Root Detection:** Fence priority (```` ```json ````, ```` ```JSON ````, ```` ``` ````), schema root hint (`type == "object"` ignores leading `[1]`), and speculative prose bracket trap recovery (re-anchoring if an unfenced prose `[1]` or `{note}` is followed by prose and then a fence or real key-value container).
- **JSONC Comments:** `// ...` and `/* ... */` (including truncated `/*` at EOF) outside string literals; preserved inside strings.
- **Unescaped Interior Quotes:** Context-aware deterministic lookahead (`OBJECT_KEY`, `OBJECT_VALUE`, `ARRAY_ELEMENT`, `ROOT_PRIMITIVE`) that pauses (`NEED_MORE`) at chunk boundaries when `eof=False` to preserve streaming determinism.
- **Chunk-Safe Escapes:** Incomplete `\`, `\u`, `\uXX`, or split surrogate pairs pause at the chunk boundary during `feed()` and flush/drop cleanly on `finalize()`.
- **Stack-Based Explicit Frame Machine:** Explicit `list[ContainerFrame]` avoids Python call-stack recursion limits (supports 500+ nesting levels). Handles trailing/duplicate/missing commas, missing colons, mismatched closing brackets, Python/JS literals (`True`/`False`/`None`/`undefined`/`NaN`/`Infinity`), and malformed numbers (`.5`, `-.5`, `+42`, `42.`, `1e`, `1_000_000`).
- **Streaming Snapshot Rules:** No phantom incomplete keys, no incomplete keyword flickering, immediate streaming of in-flight string values, and isolated structural cloning so caller mutations cannot corrupt parser state.

## 4. Schema AST & Coercer

- **Schema Inputs:** JSON Schema `dict` (including `$defs`/`definitions` `$ref` with cycle protection, `anyOf`/`oneOf`/`allOf`), `typing.TypedDict` (`Required`/`NotRequired`/`Annotated`/`total`), `@dataclass` (with `default` and `default_factory`), duck-typed Pydantic v2 models, and Python typing annotations (`list`, `dict`, `tuple`, `Union`/`|`, `Optional`, `Literal`, `Enum`).
- **Coercion & Normalization:** Unambiguous canonical key normalization (lowercase + strip `_`/`-`), currency/comma/percentage number cleaning, `bool`-before-`int` subtype safety, boolean string parsing, double-encoded JSON string unwrapping, scalar-to-list wrapping, case-insensitive `Literal`/`Enum` matching, 2-pass union resolution, required default synthesis, extra-field pruning, and `return_instance` hydration.

## 5. Performance Target

- 50 KB malformed & truncated LLM payload repaired in `< 5.0 ms` median single-thread latency.
- 1,000-chunk streaming completes in linear time without quadratic slowdown.
