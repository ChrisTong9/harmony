"""Extract explicitly retained sources inside confirmed disjoint regions.

The existing two-separation limit is a budget, not a restriction on source
categories. Overlapping or incompletely observed targets use the ordinary
single-query extraction instead of summing potentially duplicated estimates.
"""

from copy import deepcopy
from dataclasses import asdict
import math
import subprocess
from pathlib import Path
from tempfile import mkdtemp

from audio_edit.analyzers.removal_focus import file_sha256
from audio_edit.policies.removal.retained_complement import whole_file_scope

MAX_SOURCE_CALLS = 2


def _ranges(rows, duration):
    ranges = []
    for row in rows:
        a, b = row.get("start_time"), row.get("end_time")
        if (
            not all(type(t) in (int, float) and math.isfinite(t) for t in (a, b))
            or not 0 <= a < b <= duration
        ):
            return None
        ranges.append((a, b))
    ranges.sort()
    if any(a < prev_b for (_, prev_b), (a, _) in zip(ranges, ranges[1:])):
        return None
    return ranges


def decide(ctx, plan):
    no = dict(eligible=False, reason="No complete structured retained-source inventory")
    if (
        plan.backend != "samaudio"
        or plan.mode != "text"
        or plan.result_mode != "result"
        or plan.temporal_status not in {"not_requested", "resolved"}
        or plan.time_span
        or plan.placements
        or plan.temporal_schema_error
        or not whole_file_scope(plan)
        or ctx.params.get("participant_extraction", {}).get("eligible")
    ):
        return no
    dialogue = ctx.params.get("edit_listening_dialogue") or {}
    selection = dialogue.get("selection") or {}
    if (
        dialogue.get("status") != "ready"
        or dialogue.get("operation") != "remove_sound"
        or dialogue.get("original_instruction") != ctx.user_prompt
        or selection.get("scope") != "whole_file"
        or selection.get("occurrence") != "unselected"
    ):
        return no
    first = next(
        (
            t.get("analysis")
            for t in dialogue.get("turns", [])
            if t.get("action") == "qwen" and t.get("audio_source") == "original"
        ),
        None,
    )
    current = (ctx.params.get("removal_perception") or {}).get("analysis") or {}
    if not isinstance(first, dict):
        return no
    digest = file_sha256(ctx.input_audio)
    if (
        first.get("audio_evidence", {}).get("sha256") != digest
        or current.get("audio_evidence", {}).get("sha256") != digest
        or first.get("source_assessments") != current.get("source_assessments")
        or any(a.get("uncertainties") or a.get("evidence_needs") for a in (first, current))
    ):
        return dict(no, reason="First retained-source evidence is changed or unbound")
    duration = first.get("media_duration")
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        return no
    rows = first.get("source_assessments")
    if not isinstance(rows, list) or not rows:
        return no
    groups = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("role") != "retain":
            return dict(no, reason="Source roles are not a complete retained-only inventory")
        query = row.get("target_sound")
        quote = row.get("instruction_quote")
        if (
            not isinstance(query, str)
            or not 0 < len(query.split()) <= 24
            or not isinstance(quote, str)
            or not quote.strip()
            or quote not in ctx.user_prompt
            or not all(
                row.get(k) is True
                for k in (
                    "target_present",
                    "target_identity_confirmed",
                    "inventory_complete",
                    "separable",
                    "retained_set_complete",
                    "only_target",
                )
            )
            or row.get("other_sounds") != []
            or not isinstance(row.get("evidence"), str)
            or not row["evidence"].strip()
        ):
            return dict(
                no, reason="Requested source identity, completeness or isolation is unknown"
            )
        groups.setdefault(query.strip(), []).append(row)
    if len(groups) < 2:
        return dict(no, reason="One retained source uses ordinary extraction")
    if len(groups) > MAX_SOURCE_CALLS:
        return dict(no, reason="Requested source count exceeds the existing separation budget")
    from audio_edit.policies.evidence import has_budget

    if not has_budget(ctx, "retention_strategy", ctx.input_audio):
        return dict(no, reason="Retained-source execution budget exhausted")
    partition, all_ranges = [], []
    for query, observations in groups.items():
        ranges = _ranges(observations, duration)
        if ranges is None:
            return dict(no, reason="Invalid or duplicate source intervals")
        partition.append(
            dict(query=query, windows=[dict(start_time=a, end_time=b) for a, b in ranges])
        )
        all_ranges.extend((a, b, query) for a, b in ranges)
    all_ranges.sort()
    if any(a < previous_b for (_, previous_b, _), (a, _, _) in zip(all_ranges, all_ranges[1:])):
        return dict(no, reason="Retained sources overlap; unconstrained stem summation is disabled")
    return dict(
        eligible=True,
        reason="Explicit retained sources have complete disjoint observed regions",
        source_queries=list(groups),
        source_regions=partition,
        input_policy="same_original_for_each_source",
        composition="disjoint_region_assignment",
        original_audio_sha256=digest,
        original_plan=asdict(plan),
        source_observation=deepcopy(first),
        maximum_separation_calls=MAX_SOURCE_CALLS,
    )


def render(ctx, plan, decision, runner):
    import numpy as np
    import soundfile as sf
    from audio_edit.models import AudioEditContext
    from audio_edit.policies.evidence import claim_once
    from audio_edit.utils.execution_outcome import open_decoded_audio

    if (
        decision.get("eligible") is not True
        or decision.get("original_audio_sha256") != file_sha256(ctx.input_audio)
        or decision.get("original_plan") != asdict(plan)
        or not 1 < len(decision.get("source_regions", [])) <= MAX_SOURCE_CALLS
    ):
        raise ValueError("Retained extraction requires unchanged bound source evidence")
    if not claim_once(ctx, "retention_strategy", ctx.input_audio):
        ctx.params.setdefault(
            "retained_vocal_activities", dict(decision, status="budget_exhausted")
        )
        return ctx
    with open_decoded_audio(ctx.input_audio) as source:
        original = source.read(dtype="float32", always_2d=True)
        rate = source.samplerate
    if not len(original) or not np.isfinite(original).all():
        raise ValueError("Invalid original audio")
    Path(runner.output_dir).mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="retained-sources-", dir=runner.output_dir)).resolve()
    output = np.zeros_like(original)
    assigned = np.zeros(len(original), dtype=bool)
    audit = dict(
        decision,
        status="attempted",
        source_outputs=[],
        separation_calls=[],
        previous_output=ctx.output_audio,
    )
    ctx.params["retained_vocal_activities"] = audit
    try:
        for source in decision["source_regions"]:
            single = deepcopy(plan)
            single.text_prompt = source["query"]
            single.removal_evidence = None
            child = AudioEditContext(ctx.user_prompt, input_audio=ctx.input_audio)
            result = runner.run_remove(child, single)
            audit["source_outputs"].append(result.output_audio)
            calls = deepcopy(result.params.get("separation_calls", []))
            audit["separation_calls"].extend(calls)
            ctx.params.setdefault("separation_calls", []).extend(calls)
            ctx.warnings.extend(result.warnings)
            with open_decoded_audio(result.output_audio) as separated:
                stem = separated.read(dtype="float32", always_2d=True)
                source_rate = separated.samplerate
            if not len(stem) or not np.isfinite(stem).all():
                raise ValueError("Empty or nonfinite retained source")
            if source_rate != rate:
                aligned_path = folder / f"aligned-{len(audit['source_outputs'])}.wav"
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
                        str(aligned_path),
                    ],
                    check=True,
                )
                stem, aligned_rate = sf.read(aligned_path, dtype="float32", always_2d=True)
                if aligned_rate != rate:
                    raise ValueError("Retained source resampling failed")
            if stem.shape[1] == 1 and original.shape[1] > 1:
                stem = np.repeat(stem, original.shape[1], axis=1)
            elif original.shape[1] == 1 and stem.shape[1] > 1:
                stem = stem.mean(axis=1, keepdims=True)
            if stem.shape[1] != original.shape[1] or abs(len(stem) - len(original)) > 2:
                raise ValueError("Retained source duration or channels changed")
            aligned = np.zeros_like(original)
            length = min(len(stem), len(original))
            aligned[:length] = stem[:length]
            stem = aligned
            audit.setdefault("alignment", []).append(
                dict(
                    source_rate=source_rate,
                    output_rate=rate,
                    original_samples=len(original),
                    normalization_applied=False,
                )
            )
            for region in source["windows"]:
                a, b = round(region["start_time"] * rate), round(region["end_time"] * rate)
                if not 0 <= a < b <= len(output) or assigned[a:b].any():
                    raise ValueError("Overlapping or invalid retained source region")
                output[a:b] = stem[a:b]
                assigned[a:b] = True
        path = folder / "retained_sources.wav"
        sf.write(path, output, rate, subtype="FLOAT")
        audit.update(
            status="executed",
            output=str(path),
            normalization_applied=False,
            original_samples=len(original),
            output_samples=len(output),
        )
        ctx.params["remove_plan"] = asdict(plan)
        ctx.params["temporal_resolution_status"] = plan.temporal_status
        ctx.params["removal_execution"] = dict(
            backend="sam_audio",
            retained_source_queries=decision["source_queries"],
            composition="disjoint_region_assignment",
        )
        ctx.output_audio = str(path)
        return ctx
    except Exception as exc:
        audit.update(status="failed_previous_output_retained", error=f"{type(exc).__name__}: {exc}")
        raise
