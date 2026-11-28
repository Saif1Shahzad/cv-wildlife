"""Helpers for the thin marimo notebooks."""
from __future__ import annotations

import contextlib
import io
import traceback


def run_cli(main, argv) -> str:
    """Run a module's main(argv) capturing stdout/stderr; never raises (errors are returned as text)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            main(list(argv))
        except SystemExit as e:
            buf.write(f"\n[exit {e.code}]")
        except Exception:  # noqa: BLE001
            buf.write("\n" + traceback.format_exc())
    txt = buf.getvalue().replace("\r", "\n")
    lines = [l for l in txt.splitlines() if "it/s]" not in l]
    return "\n".join(lines)[-6000:]
