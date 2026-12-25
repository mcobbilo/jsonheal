# `jsonheal`

**Zero-dependency, schema-aware streaming JSON repair for Python 3.10–3.14.**

`jsonheal` repairs malformed, truncated, prose-wrapped, and schema-drifted JSON emitted by Large Language Models into valid Python objects or RFC 8259 UTF-8 JSON strings—using only the Python standard library and an amortized $\mathcal{O}(N)$ resumable state machine.

---

## Key Features

- **Strictly Zero Runtime Dependencies:** `dependencies = []` in `pyproject.toml`. Supports JSON Schema `dict`s (including cycle-safe `#` and `#/$defs/...` `$ref` pointers, `"additionalProperties": false`, `anyOf`/`oneOf`/`allOf`), `TypedDict`, `@dataclass`, `NewType`, and Pydantic v2 models (`BaseModel`, `RootModel`, `ConfigDict(extra="forbid")`, `Field(alias=...)`, and recursive/discriminated unions via duck-typing without importing `pydantic`).
- **Smart Prose & Fence Detection:** Avoids the classic *prose bracket trap* (`Sure! Per rule [1], here is the payload:\n```json\n{"action": "buy"}\n````), CommonMark fence info attributes (` ```json title="out.json" `), `<think>...</think>` / `<thinking>...</thinking>` reasoning blocks, numbered-list preambles (`1. Here is the result: {"a": 1}`), and prose templates (`Format is {key: value}. Output: {"a": 1}`) identically in batch and 1-character streaming modes.
- **Amortized Linear-Time Streaming (`StreamRepairer`):** Feeds token chunks incrementally (including schema-enabled streaming via closed-subtree and open-spine prefix memoization), isolates arbitrarily many retained snapshots via Clone-on-Read Copy-on-Write (`_CowDict`/`_CowList`) wrappers (`pickle` and `copy.deepcopy` safe), handles split `\uXXXX` and surrogate pairs cleanly, suppresses phantom incomplete keys and flickering partial keywords during `feed()`, and guarantees `StreamRepairer.finalize() == repair(raw)`.
- **Schema-Guided Healing:** Discriminator-aware tagged union resolution (`BuyOrder | SellOrder`), recursive `Optional[Self]` healing and hydration, conservative single-key schema-name wrapper unwrapping (`{"ModelName": {...}}`), deterministic key ordering across `PYTHONHASHSEED`s, `camelCase` / `kebab-case` / `snake_case` normalization, currency/percent/locale number cleaning (`"$1,250.50"` → `1250.5`, `"€1.234,56"` → `1234.56`), scalar-to-list wrapping, double-encoded JSON unwrapping, `Literal`/`Enum` casing repair, `Enum`/`set`/`NaN` default sanitization, extra-field pruning, and iterative deep-tree safety (1,500+ recursive levels without `RecursionError`).
- **PEP 561 Typed:** Ships `py.typed` and passes `mypy --strict` and `ruff check` with zero warnings.

---

## Installation

```bash
pip install "jsonhealer @ git+https://github.com/mcobbilo/jsonheal.git@v0.2.0"
# or with uv:
uv add "jsonhealer @ git+https://github.com/mcobbilo/jsonheal.git@v0.2.0"
```

The distribution package is named `jsonhealer`; the Python import package is `jsonheal` (`from jsonheal import repair, StreamRepairer`). Pre-built wheels and source tarballs are also attached to [GitHub Releases](https://github.com/mcobbilo/jsonheal/releases).

---

## Quickstart

### Batch Repair (`repair` & `repair_to_json`)

```python
from jsonheal import repair, repair_to_json

raw = """
Sure! Per rule [1], here is your summary:
```json
{
  // model response
  userName: 'Ada Lovelace',
  "quote": "She said "ship it" today",
  "active": True,
  "tags": ["ai", "math",],
```
"""

data = repair(raw)
# {'userName': 'Ada Lovelace', 'quote': 'She said "ship it" today', 'active': True, 'tags': ['ai', 'math']}

rfc_json = repair_to_json(raw, indent=2)
```

Pass `strict=True` to raise `RepairError` if the input contains no recoverable JSON value, or (when `schema` is given) if required fields without explicit defaults are missing or a field value cannot be coerced to the target schema type. Pass `fill_defaults=False` with `return_instance=True` to raise `RepairError` instead of synthesizing zero-values for missing required fields.

### Repair Diagnostics (`repair_with_report`)

Use `repair_with_report()` (or `StreamRepairer.finalize_with_report()`) to inspect every syntax and schema repair applied, including high-risk flags like `truncated_number` (e.g., `60` cut off to `6`) and `has_risky_repairs`:

```python
from jsonheal import repair_with_report

result = repair_with_report('```json\n{"quantity": 6')
result.value                      # {'quantity': 6}
result.report.truncated           # True
result.report.truncated_number    # True
result.report.has_risky_repairs   # True
result.report.action_kinds        # frozenset({'stripped_markdown_fence', 'truncated_eof', 'truncated_number'})
```

Plain `repair()` stays zero-overhead and allocates no diagnostic objects.

---

## Token-by-Token Streaming (`StreamRepairer`)

```python
from jsonheal import StreamRepairer

repairer = StreamRepairer()
for chunk in [
    "Here is the output:\n```json\n",
    '{"status": "ok", "next_k',   # incomplete key is NOT emitted as a phantom key
    'ey": ',                       # key still held until first value character arrives
    '"Hel',                        # in-flight strings stream immediately -> "Hel"
    'lo", "active": tru',          # partial keyword "tru" held until completion/EOF
]:
    snapshot = repairer.feed(chunk)

final = repairer.finalize()
# {'status': 'ok', 'next_key': 'Hello', 'active': True}
```

Returned snapshots isolate open and closed subtrees via Copy-on-Write wrappers so mutating a snapshot (even deeply nested closed subtrees) never corrupts internal parser state or subsequent snapshots.

---

## Schema-Guided Healing

`jsonheal` accepts JSON Schema `dict`s, `TypedDict`, `@dataclass`, Python typing annotations, and duck-typed Pydantic v2 models:

```python
from dataclasses import dataclass, field
from enum import Enum
from jsonheal import repair

class Action(str, Enum):
    BUY = "buy"
    SELL = "sell"

@dataclass
class Order:
    item_name: str
    total_price: float
    action: Action = Action.BUY
    tags: list[str] = field(default_factory=list)

raw = '{"itemName": "GPU", "totalPrice": "$1,250.50", "action": "SELL ", "tags": "compute"}'
order = repair(raw, schema=Order, return_instance=True)
# Order(item_name='GPU', total_price=1250.5, action=<Action.SELL: 'sell'>, tags=['compute'])
```

---

## Performance

Measured on Apple Silicon (`arm64`, `benchmarks/bench_repair.py`) with a **51,343-byte (50.14 KB)** malformed & truncated LLM payload (prose bracket trap, markdown fence, ~150 nested objects, unescaped interior quotes, comments, Python literals, trailing commas, and mid-object EOF cutoff):

| Interpreter | Batch `repair()` Median (50 iters) | Streaming (1,007 × ~50B chunks) | Streaming (12,836 × 4B tokens) |
| --- | --- | --- | --- |
| Python 3.10 | **4.66 ms** | **11.0 ms** (`10.9 µs/chunk`) | **~47 ms** (`~3.7 µs/token`, `4.14x` / `4x` size) |
| Python 3.11 | **3.56 ms** | **8.4 ms** (`8.4 µs/chunk`) | **~36 ms** (`~2.8 µs/token`, `4.14x` / `4x` size) |
| Python 3.12 | **3.51 ms** | **7.6 ms** (`7.6 µs/chunk`) | **~31 ms** (`~2.4 µs/token`, `4.02x` / `4x` size) |
| Python 3.13 | **4.06 ms** | **8.4 ms** (`8.3 µs/chunk`) | **~36 ms** (`~2.8 µs/token`, `4.18x` / `4x` size) |
| Python 3.14 | **2.92 ms** | **7.7 ms** (`7.6 µs/chunk`) | **~34 ms** (`~2.7 µs/token`, `3.98x` / `4x` size) |

Run locally with:

```bash
uv run python benchmarks/bench_repair.py
```

---

## Boundary Notes

- **Ambiguous Unescaped Quotes:** When an LLM omits backslash escapes around interior double quotes, `jsonheal` resolves whether `"` closes the string or is interior via bounded deterministic lookahead (`:`, `,`, `}`, `]`, comments, or a newline followed by a new key/value). Inputs with inherent lexical ambiguity—such as `{"a": "foo", "b": "bar"}` corrupted into `{"a": "foo", "b" is fine"}`—resolve deterministically without exponential backtracking.
- **Monotonic Root Snapshots in `StreamRepairer`:** Unconfirmed top-level scalars (`"True enough, here is {...}"`) are held during `feed()` until a closing markdown fence or `finalize()` confirms no JSON container follows, ensuring `feed()` never flickers root types or regresses from a non-`None` snapshot back to `None`.
- **Big-Integer DoS Guard:** Unquoted integers up to 32,768 digits parse to exact `int` values via bounded base-$10^{1000}$ chunking without mutating `sys.set_int_max_str_digits()`; integers exceeding 32,768 digits are preserved losslessly as `str` to prevent quadratic bigint conversion DoS (CVE-2020-10735).
- **Wide-Container Snapshot Copy Bound:** Returning an independent mutable Python `dict`/`list` on every `StreamRepairer.feed()` call has an $\Omega(K)$ copy lower bound when callers retain prior snapshots across chunks on single flat $K$-key objects or $K$-item arrays (whereas normal nested LLM payloads stream in milliseconds).
- **Postamble Fences & Regional Numbers:** When an unfenced JSON object already succeeded after leading prose, only a later fence with an explicit JSON tag (` ```json `, ` ```jsonc `, ` ```json5 `, ` ```jsonl `) overrides it—stray untagged ` ``` ` fences do not. Numeric coercion focuses on standard currency symbols (`$€£¥₹`), US thousands grouping, parentheses negatives (`(1,234.50)`), and 1–2 digit decimal commas (`"12,50"`), rather than arbitrary space/dot-grouped regional strings.

---

## Development

```bash
uv sync --extra dev
uv run pytest
uv run mypy src
uv run ruff check .
uv run python benchmarks/bench_repair.py
uv build
```

## License

MIT — see [LICENSE](LICENSE).
