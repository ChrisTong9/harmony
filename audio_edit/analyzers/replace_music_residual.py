"""Apply the shared source correction to a replacement's saved first residual.

The historical module name remains import-compatible. Eligibility is independent
of source class: the same evidence and budget gates used by removal apply here.
The generated layer is retained through the original unscaled mixing equation.
"""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import mkdtemp

from audio_edit.policies.evidence import has_budget, merge_scoped_audio
from audio_edit.policies.removal import residual_query

sha = residual_query.sha


def candidate(ctx, plan, original, instruction):
    return bool(
        plan.user_prompt == instruction
        and plan.remove_plan.backend == "samaudio"
        and plan.remove_plan.result_mode == "residual"
        and plan.remove_plan.temporal_status != "unresolved"
        and not plan.remove_plan.temporal_schema_error
        and len(ctx.params.get("separation_calls", [])) == 1
        and isinstance(ctx.params.get("replacement_source_facts"), dict)
        and has_budget(ctx, "removal_correction", original)
        and not any(
            ctx.params.get(k)
            for k in (
                "replacement_residual_correction",
                "replacement_music_backing_execution",
                "replacement_source_correction",
                "replace_music_residual",
                "source_correction",
            )
        )
    )


def evidence(ctx, plan, original):
    """Validate the saved residual and the exact grid before another model call."""
    import numpy as np
    import soundfile as sf

    call = ctx.params["separation_calls"][0]
    source_fact = ctx.params["replacement_source_facts"]
    if source_fact.get("first_observation") is not True or source_fact.get("audio_sha256") != sha(
        original
    ):
        raise ValueError("A byte-bound first original observation is required")
    request = json.loads(Path(call["request"]).read_text())
    response = json.loads(Path(call["response"]).read_text())
    if (
        response != call["result"]
        or Path(request["input_audio"]).resolve() != Path(original).resolve()
    ):
        raise ValueError("First separation provenance mismatch")
    expected = asdict(plan.remove_plan)
    if any(
        request["plan"].get(k) != expected[k]
        for k in ("backend", "mode", "result_mode", "text_prompt", "time_span", "placements")
    ):
        raise ValueError("First separation query or execution scope changed")
    residual = response["output_audio"]
    child = deepcopy(ctx)
    child.input_audio, child.output_audio = str(original), residual
    windows = residual_query.execution_windows(child, plan.remove_plan)
    arrays = [
        sf.read(p, dtype="float32", always_2d=True) for p in (original, residual, ctx.output_audio)
    ]
    if len({(x.shape, sr) for x, sr in arrays}) != 1 or not all(
        np.isfinite(x).all() for x, _ in arrays
    ):
        raise ValueError("Replacement must keep the original sample grid")
    audits = ctx.params.get("mix_audit", [])
    timeline = [a for a in audits if a.get("code") == "timeline_placement"]
    mapping = [a for a in audits if a.get("code") == "original_timeline_mapping"]
    if len(timeline) != len(windows) or len(mapping) != 1:
        raise ValueError("An audited identity mixing grid is required")
    if [(t.get("actual_start"), t.get("actual_end")) for t in timeline] != windows:
        raise ValueError("Generated material placements do not match immutable removal windows")
    if any(
        t.get("timeline_op") != "overlay"
        or t.get("headroom_scale") != 1
        or t.get("original_gain") != 1
        or t.get("headroom_policy") != "no_master_normalization"
        for t in timeline
    ):
        raise ValueError("Residual and generated layer were not mixed without scaling")
    frames = len(arrays[0][0])
    m = mapping[0]
    if (
        m.get("original_samples") != frames
        or m.get("output_samples") != frames
        or m.get("segments") != [dict(original_start=0, original_end=frames, output_start=0)]
    ):
        raise ValueError("Replacement changed the original timeline")
    return child, windows


def apply(ctx, plan, original, instruction):
    if not candidate(ctx, plan, original, instruction):
        return ctx
    before = ctx.output_audio
    audit = dict(
        status="retained", first_output=before, adopted=False, first_generated_layer_unchanged=True
    )
    ctx.params["replacement_source_correction"] = audit
    child = None
    try:
        audit["first_output_sha256"] = sha(before)
        child, windows = evidence(ctx, plan, original)
        child.user_prompt = instruction
        residual = child.output_audio
        child = residual_query.apply(child, plan.remove_plan)
        audit["source_correction"] = deepcopy(child.params.get("source_correction", {}))
        if child.output_audio == residual:
            audit["reason"] = audit["source_correction"].get("reason", "First residual retained")
            return ctx
        import numpy as np
        import soundfile as sf

        y, rate = sf.read(before, dtype="float32", always_2d=True)
        r, rr = sf.read(residual, dtype="float32", always_2d=True)
        z, zr = sf.read(child.output_audio, dtype="float32", always_2d=True)
        if rate != rr or rate != zr or y.shape != r.shape or y.shape != z.shape:
            raise ValueError("Correction changed the replacement sample grid")
        final = (y.astype(np.float64) + z.astype(np.float64) - r.astype(np.float64)).astype(
            np.float32
        )
        if not np.isfinite(final).all():
            raise ValueError("Nonfinite replacement correction")
        folder = Path("audio_edit/generated")
        folder.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix="replacement-correction-", dir=folder)) / "candidate.wav"
        sf.write(output, final, rate, subtype="FLOAT")
        # Copy the first final mix outside the scope, avoiding even rounding changes there.
        corrected = merge_scoped_audio(before, str(output), windows)
        audit.update(
            status="applied",
            adopted=True,
            first_residual=residual,
            corrected_residual=child.output_audio,
            output_audio=corrected,
            output_sha256=sha(corrected),
            formula="first_output + corrected_residual - first_residual",
            windows_unchanged=True,
        )
        ctx.output_audio = corrected
        ctx.warnings.extend(child.warnings[len(ctx.warnings) :])
    except Exception as exc:
        audit.update(
            status="retained",
            reason="Correction unavailable; first output retained",
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if child is not None:
            for key in ("correction_claims", "source_correction"):
                if key in child.params:
                    ctx.params[key] = deepcopy(child.params[key])
    return ctx
