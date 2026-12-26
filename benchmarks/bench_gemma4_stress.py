"""Offline-capable Gemma 4 (`gemma4:26b`) stress-test harness for jsonheal.

Uses Python stdlib + jsonheal only (zero third-party runtime dependencies).
Evaluates 20 real-world unconstrained local LLM completions across four suites:
  - Suite 1 (freeform, 8): nested JSON with prose preambles, fences, inner quotes.
  - Suite 2 (truncated, 6): token-capped responses verifying EOF repair & diagnostics.
  - Suite 3 (schema, 4): dataclass schema hydration (camelCase, currency, enum, list wrap).
  - Suite 4 (think, 2): <think>...</think> reasoning blocks containing draft JSON.

Every case checks BOTH batch `repair_with_report()` AND 4-char token streaming parity
via `StreamRepairer.finalize() == batch_result.value`.

Usage:
    # Live run against local Ollama (requires `ollama serve` + `ollama pull gemma4:26b`):
    uv run python -u benchmarks/bench_gemma4_stress.py \
        --save-corpus corpus.json --json-out report.json

    # Deterministic offline replay (no Ollama required):
    uv run python -u benchmarks/bench_gemma4_stress.py --replay-corpus corpus.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from jsonheal import StreamRepairer, repair_with_report

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "gemma4:26b"


class Rating(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass
class TradeOrder:
    symbol: str
    limit_price: float
    rating: Rating
    tags: list[str] = field(default_factory=list)


@dataclass
class FilingSummary:
    company_name: str
    capex_billions: float
    risk_level: Rating
    footnotes: list[str] = field(default_factory=list)


@dataclass
class ClaimAudit:
    claim_id: str
    confidence_pct: float
    severity: Rating
    sources: list[str] = field(default_factory=list)


@dataclass
class LiquiditySnapshot:
    week_ending: str
    net_liquidity_billions: float
    regime: Rating
    drivers: list[str] = field(default_factory=list)


SCHEMA_MAP: dict[str, type[Any]] = {
    "TradeOrder": TradeOrder,
    "FilingSummary": FilingSummary,
    "ClaimAudit": ClaimAudit,
    "LiquiditySnapshot": LiquiditySnapshot,
}


@dataclass(frozen=True)
class StressCase:
    case_id: str
    suite: str
    prompt: str
    num_predict: int
    temperature: float = 0.2
    schema_name: str | None = None
    expect_truncated: bool = False
    expect_think_tag: bool = False


STRESS_CASES: tuple[StressCase, ...] = (
    # Suite 1: freeform (8)
    StressCase(
        "freeform_sec_alphabet",
        "freeform",
        "Write one brief sentence explaining the source, then output a markdown-fenced JSON object "
        "with keys company, ticker, capex_billions, commitments (list of {counterparty, amount_b, "
        "footnote}), and risks (list of 3 strings) for: 'Alphabet disclosed $91.4B projected 2026 "
        "capex and $118.2B of multi-year data-center leases across CoreWeave ($4.1B, fn.11) and "
        "Equinix ($2.8B, fn.14).'",
        num_predict=512,
    ),
    StressCase(
        "freeform_sec_softbank",
        "freeform",
        "Return JSON with filing_type, issuer, debt_items (list of {instrument, principal_usd_m, "
        "coupon_pct, due_year}), and summary for: 'SoftBank Group issued $1.25B 6.875% senior "
        "notes due 2031 and JPY 200B (~$1.3B) subordinated hybrids at 3.25% due 2060.'",
        num_predict=450,
    ),
    StressCase(
        "freeform_quant_rule",
        "freeform",
        "Produce JSON for a quant rule with rule_name, universe (list), entry_conditions (list of "
        "{indicator, op, threshold, lookback}), exit_conditions (list), max_hold_days, and sizing. "
        "Rule: Buy QQQ when RSI(3)<22, close>EMA(100), close<=0.99*VWAP(10); exit RSI(3)>70 or "
        "10d.",
        num_predict=450,
    ),
    StressCase(
        "freeform_backtest_audit",
        "freeform",
        "Produce JSON with exp_id, cagr_pct, sharpe, max_dd_pct, n_triggers, regime_splits (dict), "
        "verdict, and caveats (list of 3) for: 'exp_042 SPY Zweig 0.615, 13.72% CAGR, 0.936 "
        "Sharpe, -17.70% max DD, 9 triggers, Full 8/9, OOS 6/9, HOLD.'",
        num_predict=420,
    ),
    StressCase(
        "freeform_inner_quotes",
        "freeform",
        "Return JSON fact-check record with claim_id, speaker, quote (keeping the inner phrase "
        '"100% self-funded" quoted), verdict, primary_sources (list of {doc, section}), and note.',
        num_predict=420,
    ),
    StressCase(
        "freeform_hyperscalers",
        "freeform",
        "Return JSON mapping MSFT, META, AMZN, and GOOGL to objects with bottleneck, capex_note, "
        "off_balance_sheet_risk, and watch_items (list of 2 strings).",
        num_predict=550,
    ),
    StressCase(
        "freeform_etf_array",
        "freeform",
        "Return a JSON array of 5 objects for SPY, QQQ, TLT, GLD, and HYG with ticker, "
        "asset_class, duration_bucket, panic_role, and correlation_notes (list of 2 strings).",
        num_predict=512,
    ),
    StressCase(
        "freeform_options_skew",
        "freeform",
        "First add a one-line caveat referencing rule [1], then output a JSON array of 4 options "
        'observations with date, vix, vvix, term_slope, regime, and notes (mention "volmageddon").',
        num_predict=512,
    ),
    # Suite 2: truncated (6, intentionally cut off at num_predict=90)
    StressCase(
        "trunc_panic_events",
        "truncated",
        "Output ONLY a large JSON object with key 'events' containing 12 US equity panic events "
        "(1987-2026), each with year, name, spy_drawdown_pct, peak_vix, trigger, and "
        "recovery_days.",
        num_predict=90,
        expect_truncated=True,
    ),
    StressCase(
        "trunc_ai_infra",
        "truncated",
        "Output ONLY a JSON object with key 'companies' containing 10 AI infrastructure companies "
        "with ticker, role, capex_driver, financing_type, key_risk, and customer_concentration.",
        num_predict=90,
        expect_truncated=True,
    ),
    StressCase(
        "trunc_quant_rules",
        "truncated",
        "Output ONLY a JSON object with key 'rules' containing 10 mean-reversion trading rules "
        "with id, entry_formula, exit_formula, parameters, expected_win_rate, and failure_mode.",
        num_predict=90,
        expect_truncated=True,
    ),
    StressCase(
        "trunc_holdings",
        "truncated",
        "Output ONLY a JSON object with key 'holdings' containing 12 portfolio holdings with "
        "ticker, weight_pct, sector, hedge_instrument, max_dd_2022, and thesis.",
        num_predict=90,
        expect_truncated=True,
    ),
    StressCase(
        "trunc_claims",
        "truncated",
        "Output ONLY a JSON object with key 'claims' containing 10 podcast claims to fact-check "
        "with timestamp, speaker, claim_text, verifiable_metric, data_source, and risk_rating.",
        num_predict=90,
        expect_truncated=True,
    ),
    StressCase(
        "trunc_numbers_array",
        "truncated",
        "Output ONLY a JSON object with key 'metrics' containing 15 objects each with id, "
        "principal_usd, yield_bps, z_score, and status.",
        num_predict=90,
        expect_truncated=True,
    ),
    # Suite 3: schema hydration (4)
    StressCase(
        "schema_trade_order",
        "schema",
        "Return JSON (use camelCase keys: symbol, limitPrice, rating, tags) for: "
        'Buy NVDA at "$142.50", HIGH rating, single tag "momentum".',
        num_predict=220,
        schema_name="TradeOrder",
    ),
    StressCase(
        "schema_filing_summary",
        "schema",
        "Return JSON (use camelCase keys: companyName, capexBillions, riskLevel, footnotes) for: "
        'Alphabet Inc., "$91.4", HIGH risk, single footnote "Note 10 purchase obligations".',
        num_predict=220,
        schema_name="FilingSummary",
    ),
    StressCase(
        "schema_claim_audit",
        "schema",
        "Return JSON (use camelCase keys: claimId, confidencePct, severity, sources) for: "
        'Claim "CLM-07", "83.1%", MEDIUM severity, single source "SEC Q3 2026 10-Q".',
        num_predict=220,
        schema_name="ClaimAudit",
    ),
    StressCase(
        "schema_liquidity_snapshot",
        "schema",
        "Return JSON (use camelCase keys: weekEnding, netLiquidityBillions, regime, drivers) "
        'for: Week "2026-12-24", "$6,090.0", LOW regime, single driver "TGA drawdown".',
        num_predict=220,
        schema_name="LiquiditySnapshot",
    ),
    # Suite 4: <think> reasoning block containing abandoned draft JSON (2)
    StressCase(
        "think_draft_override_1",
        "think",
        "Start your reply with a <think>...</think> block where you draft "
        '{"status": "draft", "wrong": 1} and reject it, then close </think> and output the final '
        'markdown-fenced JSON {"status": "final", "ticker": "SPY", "score": 0.936}.',
        num_predict=260,
        expect_think_tag=True,
    ),
    StressCase(
        "think_draft_override_2",
        "think",
        "Start your reply with a <think>...</think> block containing a draft array "
        '[{"bad": true}], then close </think> and output the final JSON object '
        '{"verdict": "HOLD", "events": 9, "ok": true}.',
        num_predict=260,
        expect_think_tag=True,
    ),
)


def _fetch_ollama_tags(base_url: str, timeout: int = 10) -> list[str]:
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise RuntimeError(
            f"HARD FAIL: Cannot reach Ollama at {url} ({exc}). Start it with `ollama serve`."
        ) from exc
    models = payload.get("models", [])
    if not isinstance(models, list):
        raise RuntimeError(f"HARD FAIL: Unexpected /api/tags payload from {url}.")
    return [str(m.get("name", "")) for m in models if isinstance(m, dict)]


def _ollama_generate(
    base_url: str,
    model: str,
    prompt: str,
    *,
    num_predict: int,
    temperature: float,
    think: bool,
    timeout: int,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/generate"
    body: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": think,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            return data
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")[:240]
        raise RuntimeError(
            f"HARD FAIL: Ollama /api/generate HTTP {exc.code}: {err_text}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise RuntimeError(f"HARD FAIL: Ollama /api/generate failed: {exc}") from exc


def _eval_tps(resp: dict[str, Any]) -> float:
    ec = resp.get("eval_count") or 0
    ed = resp.get("eval_duration") or 0
    if isinstance(ec, (int, float)) and isinstance(ed, (int, float)) and ed > 0:
        return round(float(ec) / (float(ed) / 1e9), 2)
    return 0.0


def _stream_repair_4char(raw: str, schema: type[Any] | None) -> Any:
    repairer = StreamRepairer(schema=schema) if schema is not None else StreamRepairer()
    for i in range(0, len(raw), 4):
        repairer.feed(raw[i : i + 4])
    return repairer.finalize()


def _evaluate_case(
    case: StressCase,
    raw_text: str,
    *,
    wall_s: float,
    eval_tps: float,
    eval_count: int | None,
) -> dict[str, Any]:
    raw_ok = False
    try:
        json.loads(raw_text)
        raw_ok = True
    except Exception:
        pass

    schema_cls = SCHEMA_MAP[case.schema_name] if case.schema_name is not None else None
    batch_ok = False
    schema_ok: bool | None = None if schema_cls is None else False
    stream_parity_ok = False
    value_type = "NoneType"
    error: str | None = None
    action_kinds: list[str] = []
    truncated = False
    truncated_number = False
    has_risky_repairs = False
    found_json = False

    try:
        if schema_cls is not None:
            res = repair_with_report(raw_text, schema=schema_cls, return_instance=True)
            batch_ok = isinstance(res.value, schema_cls) and res.report.found_json
            schema_ok = batch_ok
            stream_cmp = _stream_repair_4char(raw_text, schema_cls)
            batch_plain = repair_with_report(raw_text, schema=schema_cls).value
            stream_parity_ok = stream_cmp == batch_plain
        else:
            res = repair_with_report(raw_text)
            batch_ok = isinstance(res.value, (dict, list)) and res.report.found_json
            stream_val = _stream_repair_4char(raw_text, None)
            stream_parity_ok = stream_val == res.value

        value_type = type(res.value).__name__
        action_kinds = sorted(res.report.action_kinds)
        truncated = res.report.truncated
        truncated_number = res.report.truncated_number
        has_risky_repairs = res.report.has_risky_repairs
        found_json = res.report.found_json
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    return {
        "case_id": case.case_id,
        "suite": case.suite,
        "schema_name": case.schema_name,
        "expect_truncated": case.expect_truncated,
        "expect_think_tag": case.expect_think_tag,
        "wall_s": round(wall_s, 3),
        "eval_count": eval_count,
        "eval_tok_per_s": eval_tps,
        "chars": len(raw_text),
        "raw_json_loads_ok": raw_ok,
        "jsonheal_ok": batch_ok,
        "schema_hydrated_ok": schema_ok,
        "stream_parity_ok": stream_parity_ok,
        "found_json": found_json,
        "truncated": truncated,
        "truncated_number": truncated_number,
        "has_risky_repairs": has_risky_repairs,
        "action_kinds": action_kinds,
        "value_type": value_type,
        "error": error,
    }


def _collect_live(
    base_url: str,
    model: str,
    *,
    think: bool,
    think_budget: int = 1500,
    timeout: int,
) -> tuple[list[dict[str, Any]], float]:
    tags = _fetch_ollama_tags(base_url, timeout=10)
    if not any(tag == model or tag.startswith(f"{model}:") for tag in tags):
        raise RuntimeError(
            f"HARD FAIL: Model {model!r} not found in Ollama at {base_url} "
            f"(available: {tags}). Pull it with `ollama pull {model}`."
        )

    # Warmup so model weights are resident before timing cases (disable think for fast load).
    t0 = time.perf_counter()
    _ollama_generate(
        base_url,
        model,
        "Reply with OK.",
        num_predict=8,
        temperature=0.0,
        think=False,
        timeout=timeout,
    )
    warmup_s = round(time.perf_counter() - t0, 3)
    print(
        f"Warmup complete for {model} in {warmup_s:.2f}s "
        f"(think={think}, think_budget={think_budget if think else 0})"
    )

    corpus: list[dict[str, Any]] = []
    for case in STRESS_CASES:
        effective_predict = case.num_predict + (think_budget if think else 0)
        t1 = time.perf_counter()
        resp = _ollama_generate(
            base_url,
            model,
            case.prompt,
            num_predict=effective_predict,
            temperature=case.temperature,
            think=think,
            timeout=timeout,
        )
        wall_s = time.perf_counter() - t1
        raw_text = str(resp.get("response", ""))
        thinking_text = str(resp.get("thinking", "") or "")
        if think and thinking_text and "<think>" not in raw_text:
            raw_text = f"<think>\n{thinking_text}\n</think>\n{raw_text}"
        corpus.append(
            {
                "case_id": case.case_id,
                "suite": case.suite,
                "prompt": case.prompt,
                "raw_response": raw_text,
                "wall_s": round(wall_s, 3),
                "eval_count": resp.get("eval_count"),
                "eval_tok_per_s": _eval_tps(resp),
            }
        )
    return corpus, warmup_s


def _load_replay_corpus(path: pathlib.Path) -> tuple[str, list[dict[str, Any]]]:
    if not path.is_file():
        raise RuntimeError(f"HARD FAIL: Replay corpus not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise RuntimeError(f"HARD FAIL: Invalid replay corpus schema in {path}")
    return str(data.get("model", "replay")), data["entries"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable Ollama native thinking mode (slower; wraps thinking in <think> tags).",
    )
    parser.add_argument(
        "--think-budget",
        type=int,
        default=1500,
        help="Extra num_predict tokens added per prompt when --think is set (default 1500).",
    )
    parser.add_argument(
        "--save-corpus",
        type=pathlib.Path,
        default=None,
        help="Optional path to save captured raw completions for deterministic replay.",
    )
    parser.add_argument(
        "--replay-corpus",
        type=pathlib.Path,
        default=None,
        help="Run offline against a previously saved corpus JSON (skips Ollama).",
    )
    parser.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=None,
        help="Optional path to write structured benchmark results JSON.",
    )
    parser.add_argument(
        "--min-recovery-rate",
        type=float,
        default=1.0,
        help="Exit 1 if jsonheal recovery rate falls below this fraction (default 1.0).",
    )
    args = parser.parse_args(argv)

    try:
        if args.replay_corpus is not None:
            model_label, corpus = _load_replay_corpus(args.replay_corpus)
            mode = "replay"
            warmup_s = 0.0
        else:
            model_label = args.model
            mode = "live"
            corpus, warmup_s = _collect_live(
                args.base_url,
                args.model,
                think=args.think,
                think_budget=args.think_budget,
                timeout=args.timeout,
            )
            if args.save_corpus is not None:
                args.save_corpus.parent.mkdir(parents=True, exist_ok=True)
                args.save_corpus.write_text(
                    json.dumps(
                        {
                            "model": model_label,
                            "think": args.think,
                            "entries": corpus,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                print(f"Saved corpus ({len(corpus)} entries) to {args.save_corpus}")
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    by_id = {str(item.get("case_id")): item for item in corpus if isinstance(item, dict)}
    results: list[dict[str, Any]] = []
    tps_values: list[float] = []

    for case in STRESS_CASES:
        entry = by_id.get(case.case_id)
        if entry is None:
            print(f"HARD FAIL: Missing corpus entry for case {case.case_id!r}", file=sys.stderr)
            return 1
        raw_text = str(entry.get("raw_response", ""))
        wall_s = float(entry.get("wall_s", 0.0))
        eval_tps = float(entry.get("eval_tok_per_s", 0.0))
        eval_count_raw = entry.get("eval_count")
        eval_count = int(eval_count_raw) if isinstance(eval_count_raw, (int, float)) else None
        if eval_tps > 0:
            tps_values.append(eval_tps)

        row = _evaluate_case(
            case,
            raw_text,
            wall_s=wall_s,
            eval_tps=eval_tps,
            eval_count=eval_count,
        )
        results.append(row)
        print(
            f"  [{row['suite']:9s}] {row['case_id']:26s} | raw={row['raw_json_loads_ok']!s:5s} "
            f"| heal={row['jsonheal_ok']!s:5s} | stream={row['stream_parity_ok']!s:5s} "
            f"| {row['eval_tok_per_s']:6.1f} tok/s | actions={row['action_kinds']}"
        )

    total = len(results)
    raw_passed = sum(1 for r in results if r["raw_json_loads_ok"])
    healed = sum(1 for r in results if r["jsonheal_ok"])
    parity = sum(1 for r in results if r["stream_parity_ok"])
    schema_rows = [r for r in results if r["schema_name"] is not None]
    schema_passed = sum(1 for r in schema_rows if r["schema_hydrated_ok"] is True)
    recovery_rate = healed / total if total else 0.0

    suite_breakdown: dict[str, dict[str, int]] = {}
    for suite_name in ("freeform", "truncated", "schema", "think"):
        sub = [r for r in results if r["suite"] == suite_name]
        suite_breakdown[suite_name] = {
            "total": len(sub),
            "raw_ok": sum(1 for r in sub if r["raw_json_loads_ok"]),
            "jsonheal_ok": sum(1 for r in sub if r["jsonheal_ok"]),
            "stream_parity_ok": sum(1 for r in sub if r["stream_parity_ok"]),
        }

    report: dict[str, Any] = {
        "mode": mode,
        "model": model_label,
        "warmup_s": warmup_s,
        "total_cases": total,
        "raw_json_loads_ok": raw_passed,
        "jsonheal_ok": healed,
        "recovery_rate": round(recovery_rate, 4),
        "stream_parity_ok": parity,
        "schema_total": len(schema_rows),
        "schema_hydrated_ok": schema_passed,
        "median_tok_per_s": round(statistics.median(tps_values), 2) if tps_values else None,
        "suites": suite_breakdown,
        "results": results,
    }
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {args.json_out}")

    if recovery_rate < args.min_recovery_rate:
        print(
            f"FAIL: recovery_rate {recovery_rate:.3f} < threshold {args.min_recovery_rate:.3f}",
            file=sys.stderr,
        )
        return 1
    if parity != total:
        print(
            f"FAIL: streaming parity mismatch ({parity}/{total} matched batch)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
