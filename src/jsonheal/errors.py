"""Custom exceptions for jsonheal."""

from __future__ import annotations


class RepairError(ValueError):
    """Raised when strict=True and no recoverable JSON structure exists."""
