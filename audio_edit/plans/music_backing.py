"""Use the same complete-complement evidence gate for whole-file replacement."""


def backing_request(ctx, plan, duration):
    from audio_edit.policies.removal.retained_complement import whole_file_scope

    removal = plan.remove_plan
    if (
        removal.mode != "text"
        or removal.result_mode != "residual"
        or removal.temporal_status != "resolved"
        or removal.temporal_schema_error
        or not whole_file_scope(removal)
        or removal.time_span
    ):
        return None
    edits = (plan.add_plan.intent or {}).get("edits", [])
    if len(edits) != 1:
        return None
    edit = edits[0]
    independent = (
        edit.get("audio_reference") is None
        and (edit.get("replacement_material") or {}).get("mode") == "independent_texture"
    )
    if (
        edit.get("generator") != "audio"
        or not (edit.get("audio_reference") == "structure" or independent)
        or edit.get("timeline_op") != "overlay"
        or edit.get("placement", {}).get("kind") != "cover"
    ):
        return None
    window = edit.get("shared_window", {})
    if (
        window.get("start_time") != 0
        or abs(window.get("end_time", -1) - duration) > 1e-6
        or any(
            window.get(k) is not None
            for k in ["reference_event", "event_id", "occurrence_index", "reference_source"]
        )
    ):
        return None
    if (
        len(removal.placements) != 1
        or removal.placements[0].start_time != 0
        or abs(removal.placements[0].end_time - duration) > 1e-6
    ):
        return None
    request = dict(
        original_instruction=ctx.user_prompt,
        proposed_source=plan.source_sound,
        new_source=plan.target_sound,
        window=dict(start=0, end=duration),
    )
    if independent:
        request["replacement_material"] = "independent_texture"
    return request


def decide_backing(ctx, plan, duration, *, llm=None):
    request = backing_request(ctx, plan, duration)
    if request is None:
        return dict(eligible=False, status="not_applicable", request=None, new_source_queries=0)
    from audio_edit.policies.removal.retained_complement import evaluate

    decision = evaluate(
        ctx,
        plan.remove_plan,
        llm=llm,
        facts_key="replacement_source_facts",
        attempt_key="replacement_complement_attempt",
    )
    decision["replacement_scope"] = request
    return decision
