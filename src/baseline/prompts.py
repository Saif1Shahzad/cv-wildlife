"""Prompt builders: base / p1 (rejection-enabled) / p2 (morphology-guided).

Structure follows Deng et al., "Real-Wild-VLM", CVPRW 2026; wording is our own.
Output contract: `Label|High`, `Label|Low`, or (p1/p2) `EMPTY|High`.
"""
from __future__ import annotations

PREAMBLE = (
    "You are shown {n} still frames sampled evenly in time from a single camera-trap video. "
    "Decide which animal species appears in the video."
)


def _labels_line(classes) -> str:
    return "Allowed labels: " + ", ".join(classes)


def _format_block(allow_empty: bool) -> str:
    s = ("Answer with exactly one line of the form `Label|Confidence`, where Label is one of the "
         "allowed labels and Confidence is High or Low. Output nothing else.")
    if allow_empty:
        s += " The only other permitted answer is `EMPTY|High`."
    return s


EMPTY_RULE = (
    "Rejection rule: if no part of an animal's body is clearly visible in at least one frame, "
    "answer `EMPTY|High`. Shadows, vegetation moving in the wind, light flares and image noise "
    "are not animals. Reporting an animal in an empty scene is a costly mistake, so do not guess."
)


def build_prompt(kind: str, classes, cues=None, n_frames: int = 10) -> str:
    if kind not in ("base", "p1", "p2"):
        raise ValueError(f"unknown prompt kind {kind!r}")
    parts = [PREAMBLE.format(n=n_frames), _labels_line(classes)]
    if kind in ("p1", "p2"):
        parts.append(EMPTY_RULE)
    if kind == "p2":
        if not cues:
            raise ValueError(
                "Prompt p2 needs morphology cues. Run `python -m src.baseline.derive_confusions`, then "
                "fill configs/morphology_cues.yaml (pairs: [{a, b, cue}]) from cited field guides.")
        lines = [f"- {c['a']} vs {c['b']}: {c['cue']}" for c in cues]
        parts.append("Disambiguation hints for commonly confused species:\n" + "\n".join(lines))
        parts.append("Keep your answer consistent across the frames. When colour is unreliable "
                     "(e.g. infrared night images) rely on body proportions and silhouette instead.")
    parts.append(_format_block(kind != "base"))
    return "\n\n".join(parts)
