"""Local and remote backend adapters for the benchmark."""

from datetime import datetime


def timestamp_seconds(start, end):
    """Seconds from ``start`` to ``end`` (ISO 8601 strings or datetimes).

    Returns ``None`` when either timestamp is missing or unparsable, so a
    provider that does not report a timing field yields ``None`` instead of
    an error.
    """
    try:
        if isinstance(start, str):
            start = datetime.fromisoformat(start)
        if isinstance(end, str):
            end = datetime.fromisoformat(end)
        seconds = (end - start).total_seconds()
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


# Imported after timestamp_seconds is defined: the adapters take it from
# this package namespace.
from . import aer_backend, aws_braket, ibm, lqcloud, tianyan  # noqa: E402

__all__ = ["aer_backend", "aws_braket", "ibm", "lqcloud", "tianyan",
           "timestamp_seconds"]
