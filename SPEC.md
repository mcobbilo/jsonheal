# `jsonheal` v0.1.0 — Architectural Specification

## 1. Mission & Non-Negotiable Invariants

`jsonheal` is a zero-dependency, schema-aware streaming JSON repair library for Python 3.10–3.14 designed for malformed Large Language Model (LLM) outputs.

1. **Strictly Zero Runtime Dependencies:** `dependencies = []` in `pyproject.toml`. Uses only the Python 3.10+ standard library. Supports Pydantic v2 models strictly via duck-typing (`model_json_schema`, `model_validate`) without importing `pydantic`.
2. **Amortized Linear-Time State Machine ($\mathcal{O}(N)$):** No backtracking regexes over full payloads. Uses an explicit character-by-character state machine with resumable cursor checkpoints so streaming runs in $\mathcal{O}(|\text{chunk}|)$ amortized work per chunk.
3. **Deterministic Total Function:** Identical inputs and options always produce identical outputs. Never raises `json.JSONDecodeError`. Only raises `RepairError` when `strict=True` (no recoverable JSON value or uncoercible/missing required schema fields) or when `return_instance=True` is combined with `fill_defaults=False` on incomplete inputs.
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
- **Stack-Based Explicit Frame Machine:** Explicit `list[ContainerFrame]` avoids Python call-stack recursion limits (supports 500+ nesting levels), tracking `[` arrays separately from `(` Python tuple values so parenthesized interior quotes never truncate JSON arrays. Handles trailing/duplicate/missing commas, missing colons, mismatched closing brackets, multi-word unquoted phrases/URLs, Python/JS literals (`True`/`False`/`None`/`undefined`/`NaN`/`Infinity`), and malformed numbers (`.5`, `-.5`, `+42`, `42.`, `1e`, `1_000_000`).
- **Streaming Snapshot Rules:** No phantom incomplete keys, no incomplete keyword flickering, monotonic non-`None` root snapshots, immediate streaming of in-flight string values, lossless $\mathcal{O}(1)$ buffering of long unquoted barewords and post-quote comments, and Clone-on-Read Copy-on-Write (`_CowDict`/`_CowList`) subtrees (`pickle`/`deepcopy`-safe) with `dirty_keys` spine mirroring and incremental schema-healing memoization.

## 4. Schema AST & Coercer

- **Schema Inputs:** JSON Schema `dict` (including `#` and `#/$defs/...` `$ref` pointers with post-compile recursive placeholder propagation, `"additionalProperties": false`, `anyOf`/`oneOf`/`allOf`), `typing.TypedDict` (`Required`/`NotRequired`/`Annotated`/`total`), `@dataclass` (with `default` and `default_factory`), duck-typed Pydantic v2 models (`BaseModel`, `RootModel`, `ConfigDict(extra="forbid")`, `Field(alias=...)`), and Python typing annotations (`list`, `dict`, `tuple`, `set`, `frozenset`, `NewType`, `Union`/`|`, `Optional`, `Literal`, `Enum`).
- **Coercion & Normalization:** Unambiguous canonical key normalization (lowercase + strip `_`/`-` + duck-typed field aliases), currency/comma/percentage/EU-decimal number cleaning, `bool`-before-`int` subtype safety, boolean string parsing, double-encoded JSON string unwrapping, scalar-to-list wrapping, case-insensitive `Literal`/`Enum` matching, discriminator-aware 2-pass union resolution, required default synthesis (with non-finite `NaN`/`±Inf` sanitization), extra-field pruning, and recursive + iterative (>140-depth) `return_instance` hydration.

## 5. Performance Target

- 50 KB malformed & truncated LLM payload repaired in `< 5.0 ms` median single-thread latency.
- 1,000-chunk streaming completes in linear time without quadratic slowdown.
