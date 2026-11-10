"""Extract the observed protected class with the existing SAM Audio tool."""

from dataclasses import asdict
from pathlib import Path
import subprocess
from tempfile import mkdtemp


def retain_sources(input_audio, cleaned_audio, decision):
    if not decision.get("eligible"):
        return cleaned_audio, None
    from audio_edit.analyzers.removal_focus import file_sha256

    if decision.get("scope") != "whole_file" or decision.get(
        "original_audio_sha256"
    ) != file_sha256(input_audio):
        raise ValueError("Retained complement requires unchanged whole-file source evidence")
    from audio_edit.models import AudioEditContext
    from audio_edit.plans.remove_sound_plan import RemoveSoundPlan
    from audio_edit.runners.samaudio_runner import SAMAudioRunner
    import numpy as np
    import soundfile as sf

    root = Path("audio_edit/generated")
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="sam-complement-", dir=root)).resolve()
    plan = RemoveSoundPlan(
        backend="samaudio",
        mode="text",
        result_mode="result",
        text_prompt=decision["retained_source"],
        temporal_status="resolved",
        notes="Extract the observed retained complement of the removed source.",
    )
    ctx = AudioEditContext("Extract the retained audible source", input_audio=input_audio)
    runner = SAMAudioRunner(output_dir=str(folder))
    result = runner.run_remove(ctx, plan)
    original, rate = sf.read(input_audio, always_2d=True, dtype="float32")
    extracted, sr = sf.read(result.output_audio, always_2d=True, dtype="float32")
    if sr != rate:
        resampled = folder / "resampled.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                result.output_audio,
                "-ar",
                str(rate),
                "-c:a",
                "pcm_f32le",
                str(resampled),
            ],
            check=True,
        )
        extracted, sr = sf.read(resampled, always_2d=True, dtype="float32")
    if extracted.shape[1] == 1 and original.shape[1] > 1:
        extracted = np.repeat(extracted, original.shape[1], axis=1)
    elif original.shape[1] == 1 and extracted.shape[1] > 1:
        extracted = extracted.mean(axis=1, keepdims=True)
    if extracted.shape[1] != original.shape[1] or abs(len(extracted) - len(original)) > 2:
        raise ValueError("Retained complement changed the original sample grid")
    aligned = np.zeros_like(original)
    aligned[: min(len(extracted), len(aligned))] = extracted[: len(aligned)]
    if not np.isfinite(aligned).all():
        raise ValueError("Retained complement contains nonfinite samples")
    output = folder / "retained.wav"
    sf.write(output, aligned, rate, subtype="FLOAT")
    return str(output), dict(
        status="observed_protected_source_extracted",
        previous_residual=str(cleaned_audio),
        corrected_residual=str(output),
        existing_generator_reference_retained=True,
        execution=dict(
            backend="sam_audio",
            plan=asdict(plan),
            separation_calls=result.params.get("separation_calls"),
            original_sample_grid=True,
            normalization_applied=False,
        ),
    )


# Preserve existing callers while the public action uses a source-neutral name.
retain_music_vocals = retain_sources
