"""Self-contained benchmark comparing jsonheal against stdlib json, jiter, and json-repair.

Run with optional competitors installed in an isolated environment:
    uv run --isolated --no-project --with . --with jiter --with json-repair \
        python -u benchmarks/bench_vs_competitors.py
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import pathlib
import platform
import statistics
import sys
import time
from typing import Any

import jsonheal
from jsonheal import StreamRepairer, repair, repair_with_report

try:
    import jiter  # type: ignore[import-not-found]
except ImportError:
    jiter = None

try:
    import json_repair  # type: ignore[import-not-found]
except ImportError:
    json_repair = None


def _load_bench_repair() -> Any:
    path = pathlib.Path(__file__).resolve().parent / "bench_repair.py"
    spec = importlib.util.spec_from_file_location("bench_repair", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_repair"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_clean_payload(target_bytes: int = 51_200) -> str:
    """Build a valid RFC 8259 JSON payload (~54 KB)."""
    records: list[dict[str, Any]] = []
    idx = 0
    while True:
        records.append(
            {
                "id": idx,
                "userName": f"engineer_{idx}",
                "summary": 'Review note: "ship it" with confidence',
                "metrics": {
                    "latency_ms": float(f"{idx % 97}.5"),
                    "passed": idx % 2 == 0,
                    "err": None,
                },
                "tags": ["alpha", "beta", "gamma"],
                "score": 1000,
            }
        )
        idx += 1
        if idx % 10 == 0:
            doc = json.dumps(
                {"batch_id": "llm-run-2026", "active": True, "records": records},
                indent=2,
            )
            if len(doc.encode("utf-8")) >= target_bytes:
                return doc


def build_truncated_clean_payload(clean_payload: str, fraction: float = 0.80) -> str:
    """Truncate a clean JSON payload mid-string around `fraction` of its length."""
    cut = int(len(clean_payload) * fraction)
    marker = '"Review note:'
    pos = clean_payload.find(marker, cut)
    if pos != -1 and pos - cut < 2000:
        return clean_payload[: pos + len('"Review note: \\"ship')]
    return clean_payload[:cut]


def _stats_ms(timings_ms: list[float], payload_bytes: int) -> dict[str, float]:
    s = sorted(timings_ms)
    med = statistics.median(s)
    mb = payload_bytes / (1024.0 * 1024.0)
    return {
        "min_ms": round(s[0], 4),
        "median_ms": round(med, 4),
        "mean_ms": round(statistics.mean(s), 4),
        "p95_ms": round(s[int(0.95 * (len(s) - 1))], 4),
        "median_mb_s": round(mb / (med / 1000.0), 2) if med > 0 else 0.0,
    }


def _bench_fn(fn: Any, arg: Any, iters: int, warmup: int = 3) -> tuple[dict[str, Any], Any]:
    out: Any = None
    try:
        for _ in range(warmup):
            out = fn(arg)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}, None

    timings: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn(arg)
        timings.append((time.perf_counter() - t0) * 1000.0)
    size = len(arg) if isinstance(arg, (bytes, bytearray)) else len(arg.encode("utf-8"))
    return {"ok": True, **_stats_ms(timings, size)}, out


def _record_count(val: Any) -> int | None:
    if isinstance(val, dict) and isinstance(val.get("records"), list):
        return len(val["records"])
    return None


def _pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_suite_1(clean_str: str) -> dict[str, Any]:
    clean_bytes = clean_str.encode("utf-8")
    iters = 30
    print(f"\n[Suite 1] Clean valid JSON ({len(clean_bytes)} bytes, {iters} iters)...")
    baseline = json.loads(clean_str)
    runners: list[tuple[str, Any, Any]] = [
        ("json.loads", json.loads, clean_str),
        ("jsonheal.repair", repair, clean_str),
        ("jsonheal.repair_with_report", lambda s: repair_with_report(s).value, clean_str),
    ]
    if jiter is not None:
        runners.insert(1, ("jiter.from_json", jiter.from_json, clean_bytes))
    if json_repair is not None:
        runners.append(("json_repair.loads", json_repair.loads, clean_str))

    results: dict[str, Any] = {}
    for label, fn, arg in runners:
        rec, out = _bench_fn(fn, arg, iters=iters)
        if rec["ok"]:
            rec["equals_baseline"] = out == baseline
            rec["records"] = _record_count(out)
            print(
                f"  {label:28s}: median={rec['median_ms']:7.4f} ms "
                f"({rec['median_mb_s']:7.2f} MB/s) eq={rec['equals_baseline']}"
            )
        else:
            print(f"  {label:28s}: ERROR {rec['error']}")
        results[label] = rec
    return {
        "payload_bytes": len(clean_bytes),
        "expected_records": _record_count(baseline),
        "iters": iters,
        "results": results,
    }


def run_suite_2(malformed_str: str) -> dict[str, Any]:
    mal_bytes = malformed_str.encode("utf-8")
    iters = 20
    print(
        f"\n[Suite 2] Malformed & truncated LLM payload ({len(mal_bytes)} bytes, {iters} iters)..."
    )
    runners: list[tuple[str, Any, Any]] = [
        ("json.loads", json.loads, malformed_str),
        ("jsonheal.repair", repair, malformed_str),
        ("jsonheal.repair_with_report", lambda s: repair_with_report(s).value, malformed_str),
    ]
    if jiter is not None:
        runners.insert(
            1,
            (
                "jiter.from_json(partial)",
                lambda b: jiter.from_json(b, partial_mode="trailing-strings"),
                mal_bytes,
            ),
        )
    if json_repair is not None:
        runners.append(("json_repair.loads", json_repair.loads, malformed_str))

    results: dict[str, Any] = {}
    for label, fn, arg in runners:
        rec, out = _bench_fn(fn, arg, iters=iters)
        if rec["ok"]:
            rec["return_type"] = type(out).__name__
            rec["records"] = _record_count(out)
            if isinstance(out, list) and out:
                rec["list_len"] = len(out)
                rec["list_first_item"] = repr(out[0])[:40]
            print(
                f"  {label:28s}: median={rec['median_ms']:7.4f} ms "
                f"({rec['median_mb_s']:7.2f} MB/s) type={rec['return_type']} "
                f"records={rec['records']}"
            )
        else:
            print(f"  {label:28s}: ERROR {rec['error']}")
        results[label] = rec
    return {"payload_bytes": len(mal_bytes), "iters": iters, "results": results}


def run_suite_3(trunc_str: str) -> dict[str, Any]:
    trunc_bytes = trunc_str.encode("utf-8")
    iters = 30
    print(f"\n[Suite 3a] Clean truncated JSON ({len(trunc_bytes)} bytes, {iters} iters)...")
    single_runners: list[tuple[str, Any, Any]] = [
        ("json.loads", json.loads, trunc_str),
        ("jsonheal.repair", repair, trunc_str),
        ("jsonheal.repair_with_report", lambda s: repair_with_report(s).value, trunc_str),
    ]
    if jiter is not None:
        single_runners.insert(
            1,
            (
                "jiter.from_json(partial)",
                lambda b: jiter.from_json(b, partial_mode="trailing-strings"),
                trunc_bytes,
            ),
        )
    if json_repair is not None:
        single_runners.append(("json_repair.loads", json_repair.loads, trunc_str))

    single_results: dict[str, Any] = {}
    for label, fn, arg in single_runners:
        rec, out = _bench_fn(fn, arg, iters=iters)
        if rec["ok"]:
            rec["records"] = _record_count(out)
            print(
                f"  {label:28s}: median={rec['median_ms']:7.4f} ms "
                f"({rec['median_mb_s']:7.2f} MB/s) records={rec['records']}"
            )
        else:
            print(f"  {label:28s}: ERROR {rec['error']}")
        single_results[label] = rec

    chunk_size = max(1, len(trunc_str) // 500)
    chunks = [trunc_str[i : i + chunk_size] for i in range(0, len(trunc_str), chunk_size)]
    num_chunks = len(chunks)
    print(
        f"\n[Suite 3b] Incremental chunked streaming "
        f"({num_chunks} x {chunk_size}B chunks, total {len(trunc_bytes)} bytes)..."
    )
    stream_results: dict[str, Any] = {}

    jh_timings: list[float] = []
    jh_snaps = 0
    jh_final: Any = None
    for _ in range(5):
        sr = StreamRepairer()
        snaps = 0
        t0 = time.perf_counter()
        for ch in chunks:
            if sr.feed(ch) is not None:
                snaps += 1
        jh_final = sr.finalize()
        jh_timings.append((time.perf_counter() - t0) * 1000.0)
        jh_snaps = snaps
    jh_med = statistics.median(jh_timings)
    stream_results["jsonheal.StreamRepairer"] = {
        "ok": True,
        "completed_chunks": num_chunks,
        "median_total_ms": round(jh_med, 3),
        "us_per_chunk": round((jh_med * 1000.0) / num_chunks, 2),
        "non_none_snapshots": jh_snaps,
        "records": _record_count(jh_final),
    }
    print(
        f"  {'jsonheal.StreamRepairer':28s}: total={jh_med:8.2f} ms | "
        f"{(jh_med * 1000.0) / num_chunks:7.2f} us/chunk | records={_record_count(jh_final)}"
    )

    if jiter is not None:
        j_timings: list[float] = []
        j_final: Any = None
        j_ok = 0
        for _ in range(5):
            buf = bytearray()
            ok_cnt = 0
            t0 = time.perf_counter()
            for ch in chunks:
                buf.extend(ch.encode("utf-8"))
                try:
                    j_final = jiter.from_json(bytes(buf), partial_mode="trailing-strings")
                    ok_cnt += 1
                except ValueError:
                    j_final = None
            j_timings.append((time.perf_counter() - t0) * 1000.0)
            j_ok = ok_cnt
        j_med = statistics.median(j_timings)
        stream_results["jiter_prefix_loop"] = {
            "ok": True,
            "completed_chunks": num_chunks,
            "median_total_ms": round(j_med, 3),
            "us_per_chunk": round((j_med * 1000.0) / num_chunks, 2),
            "non_none_snapshots": j_ok,
            "records": _record_count(j_final),
        }
        print(
            f"  {'jiter_prefix_loop':28s}: total={j_med:8.2f} ms | "
            f"{(j_med * 1000.0) / num_chunks:7.2f} us/chunk | records={_record_count(j_final)}"
        )

    if json_repair is not None:
        cap_s = 10.0
        buf_parts: list[str] = []
        jr_ok = 0
        jr_completed = 0
        jr_final: Any = None
        t0 = time.perf_counter()
        capped = False
        for ch in chunks:
            buf_parts.append(ch)
            try:
                jr_final = json_repair.loads("".join(buf_parts))
                if jr_final is not None:
                    jr_ok += 1
            except Exception:
                jr_final = None
            jr_completed += 1
            if (time.perf_counter() - t0) >= cap_s:
                capped = True
                break
        jr_total_ms = (time.perf_counter() - t0) * 1000.0
        stream_results["json_repair_prefix_loop"] = {
            "ok": True,
            "completed_chunks": jr_completed,
            "total_chunks": num_chunks,
            "capped": capped,
            "total_ms": round(jr_total_ms, 3),
            "us_per_chunk": round((jr_total_ms * 1000.0) / max(jr_completed, 1), 2),
            "non_none_snapshots": jr_ok,
            "records": _record_count(jr_final),
        }
        if capped:
            print(
                f"  {'json_repair_prefix_loop':28s}: CAPPED at {jr_completed}/{num_chunks} "
                f"chunks in {jr_total_ms:8.2f} ms"
            )
        else:
            print(
                f"  {'json_repair_prefix_loop':28s}: total={jr_total_ms:8.2f} ms | "
                f"{(jr_total_ms * 1000.0) / num_chunks:7.2f} us/chunk | "
                f"records={_record_count(jr_final)}"
            )

    return {
        "payload_bytes": len(trunc_bytes),
        "single_shot_iters": iters,
        "single_shot": single_results,
        "streaming_chunk_size": chunk_size,
        "streaming_num_chunks": num_chunks,
        "streaming": stream_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=None,
        help="Optional path to write structured benchmark results as JSON.",
    )
    args = parser.parse_args(argv)

    missing = [
        pkg
        for pkg, mod in (("jiter", jiter), ("json-repair", json_repair))
        if mod is None
    ]
    if missing:
        print(
            f"Note: optional competitor(s) not installed: {', '.join(missing)}.\n"
            "Run with: uv run --isolated --no-project --with . --with jiter "
            "--with json-repair python -u benchmarks/bench_vs_competitors.py"
        )

    bench_mod = _load_bench_repair()
    versions = {
        "python": platform.python_version(),
        "python_impl": platform.python_implementation(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "jsonheal": jsonheal.__version__,
        "jiter": _pkg_version("jiter"),
        "json_repair": _pkg_version("json-repair"),
    }
    print(f"Versions: {json.dumps(versions)}")

    clean_str = build_clean_payload(51_200)
    malformed_str = bench_mod.build_malformed_payload(51_200)
    trunc_str = build_truncated_clean_payload(clean_str, fraction=0.80)

    report = {
        "versions": versions,
        "suite_1_clean_50kb": run_suite_1(clean_str),
        "suite_2_malformed_50kb": run_suite_2(malformed_str),
        "suite_3_truncated_50kb": run_suite_3(trunc_str),
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark results to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
