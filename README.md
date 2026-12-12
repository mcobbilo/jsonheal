# `jsonheal`

**Zero-dependency, schema-aware streaming JSON repair for Python 3.10–3.14.**

`jsonheal` repairs malformed, truncated, prose-wrapped, and schema-drifted JSON emitted by Large Language Models into valid Python objects or RFC 8259 UTF-8 JSON strings—using only the Python standard library and an amortized $\mathcal{O}(N)$ resumable state machine.

---

## Key Features

- **Strictly Zero Runtime Dependencies:** `dependencies = []` in `pyproject.toml`. Supports JSON Schema `dict`s (including cycle-safe `$defs`/`$ref`, `anyOf`/`oneOf`/`allOf`), `TypedDict`, `@dataclass`, and Pydantic v2 models (via duck-typing `model_json_schema()` and `model_validate()` without importing `pydantic`).
- **Smart Prose & Fence Detection:** Avoids the classic *prose bracket trap* (`Sure! Per rule [1], here is the payload:\n```json\n{"action": "buy"}\n````), numbered-list preambles (`1. Here is the result: {"a": 1}`), and prose templates (`Format is {key: value}. Output: {"a": 1}`) identically in batch and 1-character streaming modes.
- **Amortized Linear-Time Streaming (`StreamRepairer`):** Feeds token chunks incrementally without full-buffer re-scans, clones only the active open container spine using Copy-on-Write (`_CowDict`/`_CowList`) closed-subtree caching (isolating caller mutations at any depth in $\mathcal{O}(\text{depth})$ per chunk), handles split `\uXXXX` and surrogate pairs cleanly, suppresses phantom incomplete keys and flickering partial keywords during `feed()`, and guarantees `StreamRepairer.finalize() == repair(raw)`.
- **Schema-Guided Healing:** Deterministic key ordering across `PYTHONHASHSEED`s, `camelCase` / `kebab-case` / `snake_case` normalization, currency/percent/locale number cleaning (`"$1,250.50"` → `1250.5`, `"€1.234,56"` → `1234.56`), scalar-to-list wrapping, double-encoded JSON unwrapping, `Literal`/`Enum` casing repair, `Enum`/`set` default serialization, extra-field pruning, and iterative deep-tree safety (1,500+ recursive levels without `RecursionError`).
- **PEP 561 Typed:** Ships `py.typed` and passes `mypy --strict` and `ruff check` with zero warnings.

---

## Installation

```bash
pip install jsonheal
# or with uv:
uv add jsonheal
```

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

Pass `strict=True` to raise `RepairError` if the input contains no recoverable JSON value.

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
| Python 3.10 | **4.96 ms** | **10.6 ms** (`10.6 µs/chunk`) | **~39 ms** (`~3.0 µs/token`) |
| Python 3.11 | **3.45 ms** | **7.6 ms** (`7.6 µs/chunk`) | **~29 ms** (`~2.3 µs/token`) |
| Python 3.12 | **3.32 ms** | **7.1 ms** (`7.1 µs/chunk`) | **~29 ms** (`~2.3 µs/token`) |
| Python 3.13 | **3.92 ms** | **7.8 ms** (`7.7 µs/chunk`) | **~31 ms** (`~2.4 µs/token`) |
| Python 3.14 | **3.13 ms** | **6.9 ms** (`6.9 µs/chunk`) | **~27 ms** (`~2.1 µs/token`) |

Run locally with:

```bash
uv run python benchmarks/bench_repair.py
```

---

## Boundary Notes

- **Ambiguous Unescaped Quotes:** When an LLM omits backslash escapes around interior double quotes, `jsonheal` resolves whether `"` closes the string or is interior via bounded deterministic lookahead (`:`, `,`, `}`, `]`, comments, or a newline followed by a new key/value). Inputs with inherent lexical ambiguity—such as `{"a": "foo", "b": "bar"}` corrupted into `{"a": "foo", "b" is fine"}`—resolve deterministically without exponential backtracking.
- **Big-Integer DoS Guard:** Unquoted integers exceeding Python's `sys.get_int_max_str_digits()` limit (4,300 digits by default, CVE-2020-10735) are preserved losslessly as `str` rather than disabling CPython's quadratic bigint conversion guard.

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
