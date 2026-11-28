"""Parse `Label|High|Low` model outputs (format after Deng et al., CVPRW 2026)."""
from __future__ import annotations

import re

_RE = re.compile(r"^\s*([^|]+?)\s*\|\s*(High|Low)\s*[.!]?\s*$", re.I)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", s.strip().lower()))


def parse_output(text: str, classes) -> dict:
    """-> {label, conf, status}; status in ok | invalid_label | parse_error."""
    first = next((l for l in (text or "").splitlines() if l.strip()), "")
    m = _RE.match(first)
    if not m:
        return {"label": None, "conf": None, "status": "parse_error"}
    label, conf = m.group(1), m.group(2).capitalize()
    if norm(label) == "empty":
        return {"label": "EMPTY", "conf": conf, "status": "ok"}
    lookup = {norm(c): c for c in classes}
    if norm(label) in lookup:
        return {"label": lookup[norm(label)], "conf": conf, "status": "ok"}
    return {"label": label.strip(), "conf": conf, "status": "invalid_label"}
