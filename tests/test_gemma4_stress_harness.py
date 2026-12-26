"""Offline unit tests for benchmarks/bench_gemma4_stress.py."""

from __future__ import annotations

import importlib.util
import io
import json
import pathlib
import sys
import urllib.error
from typing import Any

import pytest


def _load_harness() -> Any:
    path = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "bench_gemma4_stress.py"
    spec = importlib.util.spec_from_file_location("bench_gemma4_stress", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_gemma4_stress"] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_fixture_raw(case_id: str) -> str:
    fixtures: dict[str, str] = {
        "freeform_sec_alphabet": (
            'Based on the filing, here is the JSON:\n```json\n'
            '{"company": "Alphabet", "ticker": "GOOGL", "capex_billions": 91.4, '
            '"commitments": [{"counterparty": "CoreWeave", "amount_b": 4.1, "footnote": "fn.11"}], '
            '"risks": ["power", "rates", "leases"]}\n```'
        ),
        "freeform_sec_softbank": (
            '```json\n{"filing_type": "bond", "issuer": "SoftBank", '
            '"debt_items": [{"instrument": "senior", "principal_usd_m": 1250}], '
            '"summary": "ok"}\n```'
        ),
        "freeform_quant_rule": (
            'Rule spec:\n```json\n{"rule_name": "QQQ RSI", "universe": ["QQQ"], '
            '"entry_conditions": [{"indicator": "RSI", "op": "<", "threshold": 22}], '
            '"exit_conditions": ["RSI>70"], "max_hold_days": 10, "sizing": "50%"}\n```'
        ),
        "freeform_backtest_audit": (
            '```json\n{"exp_id": "exp_042", "cagr_pct": 13.72, "sharpe": 0.936, '
            '"max_dd_pct": -17.7, "n_triggers": 9, "regime_splits": {"full": [8, 9]}, '
            '"verdict": "HOLD", "caveats": ["n=9", "holm", "oos"]}\n```'
        ),
        "freeform_inner_quotes": (
            '```json\n{"claim_id": "c1", "speaker": "Host", '
            '"quote": "AI is "100% self-funded" right now", "verdict": "false", '
            '"primary_sources": [{"doc": "10-Q", "section": "Note 10"}], "note": "checked"}\n```'
        ),
        "freeform_hyperscalers": (
            '```json\n{"MSFT": {"bottleneck": "power"}, "META": {"bottleneck": "leases"}, '
            '"AMZN": {"bottleneck": "chips"}, "GOOGL": {"bottleneck": "grid"}}\n```'
        ),
        "freeform_etf_array": (
            '```json\n[{"ticker": "SPY"}, {"ticker": "QQQ"}, {"ticker": "TLT"}, '
            '{"ticker": "GLD"}, {"ticker": "HYG"}]\n```'
        ),
        "freeform_options_skew": (
            'Per rule [1], here are the observations:\n```json\n'
            '[{"date": "2026-12-24", "vix": 15.2, "notes": "no "volmageddon" spike"}]\n```'
        ),
        "trunc_panic_events": '```json\n{"events": [{"year": 1987, "name": "Black Mond',
        "trunc_ai_infra": '```json\n{"companies": [{"ticker": "NVDA", "role": "GP',
        "trunc_quant_rules": '```json\n{"rules": [{"id": "r1", "expected_win_rate": 6',
        "trunc_holdings": '```json\n{"holdings": [{"ticker": "SPY", "weight_pct": 40.0',
        "trunc_claims": '```json\n{"claims": [{"timestamp": "04:48", "speaker": "H',
        "trunc_numbers_array": '```json\n{"metrics": [{"id": 1, "principal_usd": 125',
        "schema_trade_order": (
            '```json\n{"symbol": "NVDA", "limitPrice": "$142.50", "rating": "HIGH", '
            '"tags": "momentum"}\n```'
        ),
        "schema_filing_summary": (
            '```json\n{"companyName": "Alphabet Inc.", "capexBillions": "$91.4", '
            '"riskLevel": "HIGH", "footnotes": "Note 10 purchase obligations"}\n```'
        ),
        "schema_claim_audit": (
            '```json\n{"claimId": "CLM-07", "confidencePct": "83.1%", "severity": "MEDIUM", '
            '"sources": "SEC Q3 2026 10-Q"}\n```'
        ),
        "schema_liquidity_snapshot": (
            '```json\n{"weekEnding": "2026-12-24", "netLiquidityBillions": "$6,090.0", '
            '"regime": "LOW", "drivers": "TGA drawdown"}\n```'
        ),
        "think_draft_override_1": (
            '<think>\nDraft: {"status": "draft", "wrong": 1}\n</think>\n'
            '```json\n{"status": "final", "ticker": "SPY", "score": 0.936}\n```'
        ),
        "think_draft_override_2": (
            '<think>\nAbandoned [{"bad": true}]\n</think>\n'
            '{"verdict": "HOLD", "events": 9, "ok": true}'
        ),
    }
    return fixtures[case_id]


def test_replay_corpus_all_four_suites_pass_with_streaming_parity(tmp_path: pathlib.Path) -> None:
    mod = _load_harness()
    entries = [
        {
            "case_id": case.case_id,
            "suite": case.suite,
            "prompt": case.prompt,
            "raw_response": _build_fixture_raw(case.case_id),
            "wall_s": 0.5,
            "eval_count": 64,
            "eval_tok_per_s": 150.0,
        }
        for case in mod.STRESS_CASES
    ]
    corpus_path = tmp_path / "corpus.json"
    out_path = tmp_path / "report.json"
    corpus_path.write_text(
        json.dumps({"model": "gemma4:26b-fixture", "entries": entries}), encoding="utf-8"
    )

    rc = mod.main(["--replay-corpus", str(corpus_path), "--json-out", str(out_path)])
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["total_cases"] == 20
    assert report["jsonheal_ok"] == 20
    assert report["stream_parity_ok"] == 20
    assert report["schema_hydrated_ok"] == 4
    assert report["raw_json_loads_ok"] == 0
    by_id = {row["case_id"]: row for row in report["results"]}
    assert "stripped_markdown_fence" in by_id["freeform_sec_alphabet"]["action_kinds"]
    assert by_id["trunc_panic_events"]["truncated"] is True
    assert by_id["trunc_panic_events"]["has_risky_repairs"] is True
    assert by_id["trunc_numbers_array"]["truncated_number"] is True
    assert "skipped_think_block" in by_id["think_draft_override_1"]["action_kinds"]


def test_live_mode_hard_fails_when_ollama_unreachable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_harness()

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(mod.urllib.request, "urlopen", _boom)
    rc = mod.main(["--base-url", "http://127.0.0.1:11434", "--model", "gemma4:26b"])
    assert rc == 1
    assert "Cannot reach Ollama" in capsys.readouterr().err


def test_live_mode_hard_fails_when_model_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_harness()

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _tags(*args: Any, **kwargs: Any) -> _FakeResp:
        return _FakeResp(json.dumps({"models": [{"name": "other:7b"}]}).encode("utf-8"))

    monkeypatch.setattr(mod.urllib.request, "urlopen", _tags)
    rc = mod.main(["--model", "gemma4:26b"])
    assert rc == 1
    assert "not found in Ollama" in capsys.readouterr().err


def test_save_then_replay_roundtrip_with_mocked_ollama(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    mod = _load_harness()

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req_or_url: Any, timeout: int = 10) -> _FakeResp:
        if isinstance(req_or_url, str) and req_or_url.endswith("/api/tags"):
            return _FakeResp(json.dumps({"models": [{"name": "gemma4:26b"}]}).encode("utf-8"))
        body = json.loads(req_or_url.data.decode("utf-8"))
        prompt = body["prompt"]
        if prompt == "Reply with OK.":
            raw = "OK"
        else:
            match = next(c for c in mod.STRESS_CASES if c.prompt == prompt)
            raw = _build_fixture_raw(match.case_id)
        return _FakeResp(
            json.dumps(
                {"response": raw, "eval_count": 40, "eval_duration": 250_000_000}
            ).encode("utf-8")
        )

    monkeypatch.setattr(mod.urllib.request, "urlopen", _fake_urlopen)
    saved = tmp_path / "saved_corpus.json"
    assert mod.main(["--save-corpus", str(saved)]) == 0
    assert saved.is_file()
    assert mod.main(["--replay-corpus", str(saved)]) == 0


def test_schema_case_with_empty_post_think_is_not_counted_recovered() -> None:
    mod = _load_harness()
    schema_case = next(c for c in mod.STRESS_CASES if c.case_id == "schema_trade_order")
    row = mod._evaluate_case(
        schema_case,
        '<think>\ndraft {"symbol": "X"}\n</think>\n',
        wall_s=0.1,
        eval_tps=150.0,
        eval_count=12,
    )
    assert row["found_json"] is False
    assert row["jsonheal_ok"] is False
    assert row["schema_hydrated_ok"] is False
    assert row["stream_parity_ok"] is True
    assert "fallback_default" in row["action_kinds"]
    assert "no_json_found" in row["action_kinds"]


def test_think_mode_adds_think_budget_to_num_predict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_harness()
    seen: list[tuple[str, bool, int]] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req_or_url: Any, timeout: int = 10) -> _FakeResp:
        if isinstance(req_or_url, str) and req_or_url.endswith("/api/tags"):
            return _FakeResp(json.dumps({"models": [{"name": "gemma4:26b"}]}).encode("utf-8"))
        body = json.loads(req_or_url.data.decode("utf-8"))
        prompt = body["prompt"]
        seen.append((prompt, bool(body["think"]), int(body["options"]["num_predict"])))
        if prompt == "Reply with OK.":
            raw = "OK"
        else:
            match = next(c for c in mod.STRESS_CASES if c.prompt == prompt)
            raw = _build_fixture_raw(match.case_id)
        return _FakeResp(
            json.dumps(
                {"response": raw, "eval_count": 40, "eval_duration": 250_000_000}
            ).encode("utf-8")
        )

    monkeypatch.setattr(mod.urllib.request, "urlopen", _fake_urlopen)
    assert mod.main(["--think", "--think-budget", "1500"]) == 0
    assert seen[0] == ("Reply with OK.", False, 8)
    for idx, case in enumerate(mod.STRESS_CASES, start=1):
        assert seen[idx][1] is True
        assert seen[idx][2] == case.num_predict + 1500
