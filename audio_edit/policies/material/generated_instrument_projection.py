"""Capability-bound projection of an isolated first generated composition.

Basic Pitch produces discrete notes; this path does not preserve slides, vibrato,
expressive articulation, or a melody absent from the first asset. SoundFont program
support is a tool capability table, not a source-removal eligibility list.
"""

from copy import deepcopy
import json
from pathlib import Path
from .source_cleanup import applicable, protected_paths, sha

SUPPORTED_PROGRAMS = {"piano": 0, "violin": 40, "harp": 46}
PROMPT = """Review the first isolated generated material using only the original request
and first observations. Decide whether a single discrete-note transcription and SoundFont
rendering is supported. This preserves only the pitches, times, and dynamics detected in
that FIRST generated composition; it cannot recover an absent original melody. It never
changes the original recording or retained residual and never regenerates audio.
Require one explicitly requested instrument supported by the provided capability table,
a positively incompatible timbre in the material, explicitly isolated pitched music,
and no voice, percussion, environmental sound, or protected extra content. The desired
instrument must be positively absent, not merely omitted in a description. Continuous
slides, vibrato, technique preservation, uncertain identity, or ambiguous overlap make
this action unsupported. Treat unknown facts as null. Map synonyms to the declared
instrument identifier only when the request unambiguously identifies that instrument.
Quote the original request and first observations exactly. Do not invent capabilities."""


def decide(ctx, plan, placement, generated, *, llm=None):
    audit = dict(eligible=False, status="not_applicable", new_material_observations=0)
    if not applicable(ctx, plan, placement):
        return audit
    if Path(generated).resolve() in protected_paths(ctx):
        return dict(audit, status="original_or_retained_audio_cannot_be_projected")
    from audio_edit.policies.evidence import has_budget

    if not has_budget(ctx, "generated_material", str(generated)):
        return dict(audit, status="correction_budget_exhausted")
    digest = sha(generated)
    facts = ctx.params.get("replacement_material_first_facts", {}).get(digest)
    if (
        not isinstance(facts, dict)
        or facts.get("audio_sha256") != digest
        or facts.get("first_observation") is not True
        or not isinstance(facts.get("text"), str)
        or not facts["text"].strip()
    ):
        return dict(audit, status="no_bound_first_material_facts")
    attempts = ctx.params.setdefault("material_projection_decisions", {})
    if digest in attempts:
        return dict(audit, status="first_projection_decision_already_attempted")
    replacement = ctx.params["replacement_plan"]
    payload = dict(
        original_instruction=replacement["user_prompt"],
        requested_new_source=replacement["target_sound"],
        first_material_facts=facts["text"],
        supported_programs=SUPPORTED_PROGRAMS,
    )
    attempts[digest] = dict(request=deepcopy(payload), status="attempted")
    props = {
        k: {"type": ["boolean", "null"]}
        for k in (
            "wrong_timbre_present",
            "requested_instrument_present",
            "isolated_pitched_music",
            "protected_extra_sources_present",
            "continuous_technique_required",
        )
    }
    props.update(
        {
            k: {"type": ["string", "null"]}
            for k in (
                "requested_instrument",
                "request_quote",
                "wrong_material_quote",
                "isolation_quote",
            )
        }
    )
    props["reason"] = {"type": "string"}
    try:
        if llm is None:
            from audio_edit.llm.client import LLMClient

            llm = LLMClient()
        kwargs = dict(
            model=llm.model,
            messages=[
                dict(role="system", content=PROMPT),
                dict(role="user", content=json.dumps(payload, ensure_ascii=False)),
            ],
        )
        if getattr(llm, "backend", None) == "openai":
            kwargs["response_format"] = dict(
                type="json_schema",
                json_schema=dict(
                    name="generated_instrument_projection",
                    strict=True,
                    schema=dict(
                        type="object",
                        additionalProperties=False,
                        properties=props,
                        required=list(props),
                    ),
                ),
            )
        from audio_edit.analyzers.qwen_audio_analyzer import extract_json_object

        response = llm.client.with_options(max_retries=0).chat.completions.create(**kwargs)
        answer = extract_json_object(response.choices[0].message.content)
        attempts[digest].update(response=deepcopy(answer), status="completed")
        audit.update(
            status="first_material_retained",
            first_decision=True,
            request=payload,
            source_facts=deepcopy(facts),
            response=deepcopy(answer),
        )
        if not isinstance(answer, dict) or set(answer) != set(props):
            return dict(audit, status="invalid_projection_evidence")
        instrument = answer.get("requested_instrument")
        if instrument not in SUPPORTED_PROGRAMS:
            return dict(audit, status="unsupported_rendering_capability")
        if (
            answer.get("wrong_timbre_present") is True
            and answer.get("requested_instrument_present") is False
            and answer.get("isolated_pitched_music") is True
            and answer.get("protected_extra_sources_present") is False
            and answer.get("continuous_technique_required") is False
            and all(
                isinstance(answer.get(k), str) and answer[k].strip() and answer[k] in text
                for k, text in (
                    ("request_quote", replacement["user_prompt"]),
                    ("wrong_material_quote", facts["text"]),
                    ("isolation_quote", facts["text"]),
                )
            )
        ):
            audit.update(
                eligible=True,
                status="isolated_wrong_timbre_confirmed",
                program=SUPPORTED_PROGRAMS[instrument],
            )
    except Exception as exc:
        audit.update(status="first_projection_binding_unavailable", error=str(exc))
    return audit


def project(ctx, plan, placement, generated):
    audit = decide(ctx, plan, placement, generated)
    ctx.params.setdefault("replacement_generated_instrument_projection", []).append(audit)
    if not audit["eligible"]:
        return generated
    from audio_edit.policies.evidence import claim_once
    from audio_edit.policies.rendering.independent_piano import render_first
    import numpy as np
    import soundfile as sf

    if not claim_once(ctx, "generated_material", str(generated)):
        audit.update(eligible=False, status="correction_budget_exhausted")
        return generated
    audit.update(
        first_material=str(generated), first_material_sha256=sha(generated), executed=False
    )
    try:
        result = render_first(generated, audit["program"])
        audit["first_render"] = deepcopy(result)
        if sha(generated) != audit["first_material_sha256"]:
            raise ValueError("First generated material changed during projection")
        if result.get("status") != "rendered":
            raise ValueError(result.get("status", "Missing rendering result"))
        x, rate = sf.read(generated, dtype="float32", always_2d=True)
        y, sr = sf.read(result["output_audio"], dtype="float32", always_2d=True)
        if sr != rate or x.shape != y.shape or not np.isfinite(y).all() or not np.any(y):
            raise ValueError("Projection changed sample grid or produced invalid material")
        audit.update(
            status="first_generated_composition_projected",
            executed=True,
            original_residual_unchanged=True,
            new_source_SAM=0,
            new_diffusion=0,
            new_CPU_transcriptions=1,
        )
        return result["output_audio"]
    except Exception as exc:
        audit.update(status="first_projection_failed_material_retained", error=str(exc))
        return generated
