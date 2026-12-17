"""Markdown and CSV summary table generators."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def write_table_csv_and_markdown(
    rows: list[dict[str, Any]],
    csv_path: str | Path,
    md_path: str | Path | None = None,
    title: str | None = None,
) -> None:
    c_path = Path(csv_path)
    c_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        c_path.write_text("", encoding="utf-8")
        if md_path:
            Path(md_path).write_text(f"# {title or 'Empty Table'}\n\n_No rows._\n", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with c_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    if md_path:
        m_path = Path(md_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        if title:
            lines.append(f"# {title}\n")
        header = "| " + " | ".join(fieldnames) + " |"
        sep = "| " + " | ".join("---" for _ in fieldnames) + " |"
        lines.append(header)
        lines.append(sep)
        for r in rows:
            vals = [str(r.get(col, "")) for col in fieldnames]
            lines.append("| " + " | ".join(vals) + " |")
        m_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
