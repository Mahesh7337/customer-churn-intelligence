import csv
import io
from typing import Any


def safe_csv_cell(value: object) -> str:
    """Escape formula-injection prefixes (=, +, -, @) in exported CSV cells."""
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@"):
        return f"'{text}"
    return text


def dict_to_csv_bytes(rows: list[tuple[str, Any]]) -> bytes:
    """Serialize key-value metric pairs to formula-safe UTF-8 CSV bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Metric", "Value"])
    for key, val in rows:
        writer.writerow([safe_csv_cell(key), safe_csv_cell(val)])
    return buf.getvalue().encode("utf-8")


def records_to_csv_bytes(items: list[dict[str, Any]]) -> bytes:
    """Serialize a list of record dictionaries to formula-safe UTF-8 CSV bytes."""
    if not items:
        return b""
    buf = io.StringIO()
    cols = list(items[0].keys())
    writer = csv.writer(buf)
    writer.writerow(cols)
    for row in items:
        writer.writerow([safe_csv_cell(row.get(col)) for col in cols])
    return buf.getvalue().encode("utf-8")
