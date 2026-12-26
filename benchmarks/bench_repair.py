"""Performance benchmark harness for jsonheal."""

from __future__ import annotations

import os
import platform
import statistics
import sys
import time

from jsonheal import StreamRepairer, repair


def build_malformed_payload(target_bytes: int = 51_200) -> str:
    """Construct a ~50 KB malformed and truncated LLM JSON payload."""
    header = (
        "Sure! Per rule [1], here is the extracted structured dataset:\n"
        "```json\n"
        "{\n"
        '  // generated batch payload\n'
        '  "batch_id": "llm-run-2026",\n'
        '  "active": True,\n'
        '  "records": [\n'
    )
    chunks: list[str] = [header]
    total_len = len(header)
    idx = 0
    while total_len < target_bytes:
        entry = (
            f"    {{\n"
            f'      "id": {idx},\n'
            f'      "userName": "engineer_{idx}",\n'
            f'      "summary": "Review note: "ship it" with confidence",\n'
            f'      "metrics": {{"latency_ms": {idx % 97}.5, "passed": '
            f'{"True" if idx % 2 == 0 else "False"}, "err": None}},\n'
            f'      "tags": ["alpha", "beta", "gamma",],\n'
            f'      "score": 1_000\n'
            f"    }},\n"
        )
        chunks.append(entry)
        total_len += len(entry)
        idx += 1

    # Add a mid-object truncation at EOF without closing brackets or fence
    tail = (
        "    {\n"
        f'      "id": {idx},\n'
        '      "summary": "Final partial item without clo'
    )
    chunks.append(tail)
    return "".join(chunks)


def _time_streaming(
    payload: str, step: int, *, emit_every: int = 1
) -> tuple[float, object]:
    chunks = [payload[i : i + step] for i in range(0, len(payload), step)]
    sr = StreamRepairer(emit_every=emit_every)
    t0 = time.perf_counter()
    for ch in chunks:
        sr.feed(ch)
    out = sr.finalize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return dt_ms, out


def main() -> int:
    max_median_ms = float(os.environ.get("JSONHEAL_BENCH_MAX_MS", "5.0"))
    payload = build_malformed_payload(51_200)
    quarter_payload = build_malformed_payload(12_800)
    size_kb = len(payload.encode("utf-8")) / 1024.0

    # Warmup
    baseline = None
    for _ in range(3):
        baseline = repair(payload)

    # Batch repair timing (50 iterations)
    timings_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        out = repair(payload)
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)
        assert out == baseline

    timings_ms.sort()
    min_ms = timings_ms[0]
    median_ms = statistics.median(timings_ms)
    mean_ms = statistics.mean(timings_ms)
    p95_ms = timings_ms[int(0.95 * (len(timings_ms) - 1))]

    # 1,000-chunk streaming timing (~50 bytes/chunk)
    step_50 = max(1, len(payload) // 1000)
    num_chunks_50 = len(range(0, len(payload), step_50))
    stream_50_ms, streamed_50 = _time_streaming(payload, step_50)
    per_chunk_50_us = (stream_50_ms * 1000.0) / num_chunks_50
    assert streamed_50 == baseline, "Streaming finalize() diverged from batch repair()!"

    # Realistic 4-char LLM token streaming + hardware-independent linearity ratio (12.5 KB vs 50 KB)
    stream_tok_12k_ms, _ = _time_streaming(quarter_payload, 4)
    stream_tok_50k_ms, streamed_4 = _time_streaming(payload, 4)
    num_chunks_4 = len(range(0, len(payload), 4))
    per_chunk_4_us = (stream_tok_50k_ms * 1000.0) / num_chunks_4
    scaling_ratio = stream_tok_50k_ms / max(stream_tok_12k_ms, 0.001)
    assert streamed_4 == baseline, "4-char token streaming finalize() diverged from batch repair()!"

    stream_tok_e8_ms, streamed_e8 = _time_streaming(payload, 4, emit_every=8)
    per_tok_e8_us = (stream_tok_e8_ms * 1000.0) / num_chunks_4
    assert streamed_e8 == baseline, "emit_every=8 finalize() diverged from batch repair()!"

    stream_tok_e0_ms, streamed_e0 = _time_streaming(payload, 4, emit_every=0)
    per_tok_e0_us = (stream_tok_e0_ms * 1000.0) / num_chunks_4
    assert streamed_e0 == baseline, "emit_every=0 finalize() diverged from batch repair()!"

    py_ver = platform.python_version()
    mach = platform.machine()
    print(f"Environment: Python {py_ver} ({platform.python_implementation()}) on {mach}")
    print(f"Payload size: {len(payload)} bytes ({size_kb:.2f} KB)")
    print(
        f"Batch repair (50 iters): min={min_ms:.3f} ms | "
        f"median={median_ms:.3f} ms | mean={mean_ms:.3f} ms | p95={p95_ms:.3f} ms "
        f"(limit < {max_median_ms:.1f} ms)"
    )
    print(
        f"Streaming ({num_chunks_50} x ~50B chunks): "
        f"total={stream_50_ms:.2f} ms | {per_chunk_50_us:.2f} us/chunk"
    )
    print(
        f"Streaming ({num_chunks_4} x 4B tokens): "
        f"total={stream_tok_50k_ms:.2f} ms | {per_chunk_4_us:.2f} us/token | "
        f"4x-size scaling={scaling_ratio:.2f}x"
    )
    print(
        f"Streaming coalesced ({num_chunks_4} x 4B tokens): "
        f"emit_every=8 -> {stream_tok_e8_ms:.2f} ms ({per_tok_e8_us:.2f} us/token) | "
        f"emit_every=0 -> {stream_tok_e0_ms:.2f} ms ({per_tok_e0_us:.2f} us/token)"
    )

    if median_ms >= max_median_ms:
        print(
            f"FAIL: median repair latency {median_ms:.3f} ms >= {max_median_ms:.1f} ms target",
            file=sys.stderr,
        )
        return 1
    if scaling_ratio >= 8.0:
        print(
            f"FAIL: 4x token streaming scaling ratio {scaling_ratio:.2f}x >= 8.0x (non-linear)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
