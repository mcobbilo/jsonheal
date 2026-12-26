"""Incremental, schema-aware streaming JSON repairer with report parity."""

from __future__ import annotations

from typing import Any

from .cow import _clone_json, _CowDict, _CowList, _wrap_shared_healed
from .diagnostics import RepairResult, _ReportCollector
from .parser import IncrementalParser


class StreamRepairer:
    """Incremental, schema-aware streaming JSON repairer."""

    __slots__ = (
        "_chunks_since_emit",
        "_coerce_types",
        "_compiled_schema",
        "_emit_every",
        "_factory_memo",
        "_fill_defaults",
        "_has_emitted",
        "_heal_memo",
        "_last_epoch",
        "_normalize_keys",
        "_parser",
        "_raw_chunks",
        "_return_instance",
        "_schema",
        "_strict",
        "_strip_extra_fields",
    )

    def __init__(
        self,
        schema: Any | None = None,
        *,
        coerce_types: bool = True,
        fill_defaults: bool = False,
        strip_extra_fields: bool = False,
        normalize_keys: bool = True,
        return_instance: bool = False,
        strict: bool = False,
        emit_every: int = 1,
    ) -> None:
        if isinstance(emit_every, bool) or not isinstance(emit_every, int) or emit_every < 0:
            raise ValueError("emit_every must be a non-negative integer (>= 0)")
        self._schema = schema
        self._coerce_types = coerce_types
        self._fill_defaults = fill_defaults
        self._strip_extra_fields = strip_extra_fields
        self._normalize_keys = normalize_keys
        self._return_instance = return_instance
        self._strict = strict
        self._emit_every = emit_every
        self._chunks_since_emit = 0
        self._has_emitted = False

        self._compiled_schema: Any | None = None
        root_hint: str | None = None
        if schema is not None:
            from .schema import compile_schema

            self._compiled_schema = compile_schema(schema)
            if self._compiled_schema.kind in ("object", "array"):
                root_hint = self._compiled_schema.kind

        self._parser = IncrementalParser(root_hint=root_hint)
        self._raw_chunks: list[str] = []
        self._heal_memo: dict[tuple[int, int], Any] = {}
        self._factory_memo: dict[int, Any] = {}
        self._last_epoch = -1

    @property
    def buffer(self) -> str:
        """Returns the raw accumulated stream text received so far."""
        if len(self._raw_chunks) > 1:
            joined = "".join(self._raw_chunks)
            self._raw_chunks = [joined]
            return joined
        return self._raw_chunks[0] if self._raw_chunks else ""

    def snapshot(self) -> Any | None:
        """Build and return an isolated Python snapshot of the stream state, or None."""
        snap = self._parser.snapshot()
        if snap is None:
            return None
        if self._compiled_schema is not None:
            from .coercer import heal_value

            if self._parser._root_epoch != self._last_epoch:
                self._heal_memo.clear()
                self._factory_memo.clear()
                self._last_epoch = self._parser._root_epoch

            healed = heal_value(
                snap,
                self._compiled_schema,
                coerce_types=self._coerce_types,
                fill_defaults=self._fill_defaults,
                strip_extra_fields=self._strip_extra_fields,
                normalize_keys=self._normalize_keys,
                return_instance=False,
                memo=self._heal_memo,
                factory_memo=self._factory_memo,
                wrap_shared=_wrap_shared_healed,
            )
            ht = type(healed)
            if ht is _CowDict and healed._shared:
                return _CowDict(healed, src_id=healed._src_id, shared=False)
            if ht is _CowList and healed._shared:
                return _CowList(healed, src_id=healed._src_id, shared=False)
            if ht is dict:
                return _CowDict(healed, shared=False)
            if ht is list:
                return _CowList(healed, shared=False)
            return healed
        return snap

    def feed(self, chunk: str) -> Any | None:
        """Ingest next chunk and return an isolated Python snapshot or None.

        When ``emit_every=0``, snapshots are suppressed during ``feed()`` (call
        ``snapshot()`` on demand or ``finalize()`` at EOF). When ``emit_every > 1``,
        the first non-``None`` snapshot is emitted immediately and subsequent
        snapshots are emitted every ``emit_every`` non-empty chunks.
        """
        if not isinstance(chunk, str):
            raise TypeError(f"Expected str for chunk, got {type(chunk).__name__}")
        if chunk:
            self._raw_chunks.append(chunk)
            self._parser.advance(chunk, eof=False)
        if self._emit_every == 0:
            return None
        if self._emit_every == 1:
            return self.snapshot()
        if self._has_emitted:
            if chunk:
                self._chunks_since_emit += 1
            if self._chunks_since_emit < self._emit_every:
                return None
            self._chunks_since_emit = 0
            return self.snapshot()
        snap = self.snapshot()
        if snap is not None:
            self._has_emitted = True
            self._chunks_since_emit = 0
        return snap

    def finalize(self, *, fill_defaults: bool = True) -> Any:
        """Finalize stream, apply schema healing and return_instance, and return result."""
        self._parser.advance("", eof=True)
        found, value = self._parser.result(strict=self._strict)
        if self._compiled_schema is not None:
            from .coercer import heal_value, synthesize_default

            if not found:
                value = synthesize_default(self._compiled_schema) if fill_defaults else {}
            else:
                value = _clone_json(value)
            return heal_value(
                value,
                self._compiled_schema,
                coerce_types=self._coerce_types,
                fill_defaults=fill_defaults,
                strip_extra_fields=self._strip_extra_fields,
                normalize_keys=self._normalize_keys,
                return_instance=self._return_instance,
                strict=self._strict,
            )
        return _clone_json(value)

    def finalize_with_report(self, *, fill_defaults: bool = True) -> RepairResult:
        """Finalize stream and return both the healed value and its RepairReport."""
        self._parser.advance("", eof=True)
        found, value = self._parser.result(strict=self._strict)
        collector = _ReportCollector()
        collector.add_parser_flags(self._parser.repair_flags, found_json=found)

        if self._compiled_schema is not None:
            from .coercer import heal_value, synthesize_default

            if not found:
                if fill_defaults:
                    value = synthesize_default(self._compiled_schema)
                    collector.record(
                        "fallback_default",
                        "$",
                        "No JSON found; synthesized schema default.",
                    )
                else:
                    value = {}
            else:
                value = _clone_json(value)
            healed = heal_value(
                value,
                self._compiled_schema,
                coerce_types=self._coerce_types,
                fill_defaults=fill_defaults,
                strip_extra_fields=self._strip_extra_fields,
                normalize_keys=self._normalize_keys,
                return_instance=self._return_instance,
                strict=self._strict,
                report=collector,
            )
            return RepairResult(value=healed, report=collector.build())

        return RepairResult(value=_clone_json(value), report=collector.build())

    def reset(self) -> None:
        """Clear internal buffers and state so the instance can be reused."""
        self._raw_chunks.clear()
        self._heal_memo.clear()
        self._factory_memo.clear()
        self._last_epoch = -1
        self._chunks_since_emit = 0
        self._has_emitted = False
        self._parser.reset()
