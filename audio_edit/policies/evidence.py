"""Shared evidence, attempt limits, and sample-grid guards for correction policies."""

from pathlib import Path
from threading import Lock

_CLAIM_LOCK = Lock()


def _subject(subject):
    return str(Path(str(subject)).resolve())


def has_budget(ctx, stage, subject):
    """One attempt per stage and original asset, including unsuccessful attempts.

    Callers may disable a stage with correction_budget[stage]=0. Larger values
    cannot raise the hard limit. These limits do not authorize extra model calls.
    """
    limit = ctx.params.get("correction_budget", {}).get(stage, 1)
    if type(limit) is not int or limit < 1:
        return False
    return not any(
        item.get("stage") == stage and item.get("subject") == _subject(subject)
        for item in ctx.params.get("correction_claims", [])
    )


def claim_once(ctx, stage, subject):
    """Consume before observation or execution, never refund on failure."""
    with _CLAIM_LOCK:
        if not has_budget(ctx, stage, subject):
            return False
        ctx.params.setdefault("correction_claims", []).append(
            {"stage": stage, "subject": _subject(subject), "attempt": 1}
        )
        return True


def quoted(value, text):
    return isinstance(value, str) and bool(value.strip()) and value in text


def merge_scoped_audio(reference_path, candidate_path, windows, output_dir=None):
    """Accept a same-grid candidate only inside immutable execution windows.

    The reference is the first residual for either correction action. Neither
    normalization nor resampling is allowed here. A mismatched grid fails closed.
    """
    import math
    from tempfile import mkdtemp

    import numpy as np
    import soundfile as sf

    from audio_edit.utils.execution_outcome import open_decoded_audio

    with open_decoded_audio(reference_path) as source:
        rate = source.samplerate
        reference = source.read(dtype="float32", always_2d=True)
    with open_decoded_audio(candidate_path) as source:
        candidate_rate = source.samplerate
        candidate = source.read(dtype="float32", always_2d=True)
    if (
        not len(reference)
        or rate != candidate_rate
        or reference.shape != candidate.shape
        or not np.isfinite(reference).all()
        or not np.isfinite(candidate).all()
    ):
        raise ValueError("Correction candidate must preserve the first output's sample grid")
    if not windows:
        raise ValueError("Correction requires explicit execution windows")
    output = reference.copy()
    for start, end in windows:
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (start, end)):
            raise ValueError("Invalid correction window")
        a, b = round(start * rate), round(end * rate)
        if not 0 <= a < b <= len(output):
            raise ValueError("Correction window exceeds the original timeline")
        output[a:b] = candidate[a:b]
    folder = Path(output_dir or "audio_edit/outputs")
    folder.mkdir(parents=True, exist_ok=True)
    path = Path(mkdtemp(prefix="source-correction-", dir=folder)).resolve() / "residual.wav"
    sf.write(path, output, rate, subtype="FLOAT")
    return str(path)
