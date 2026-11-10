"""Evidence-gated removal strategies and one bounded source correction."""

from audio_edit.policies.core import PolicySpec, record_policy
from . import (
    music_source_binding,
    residual_completion as residual_completion,
    residual_query,
    retained_complement,
    single_source_region,
    vocal_activity_query as vocal_activity_query,
    vocal_activity_retention,
)


LOCAL_REGION = PolicySpec(
    policy_id="removal.single_source_region",
    stage="removal",
    condition="One bound event region with explicit first-observation evidence of no overlapping source",
    evidence="Original audio identity, selected event boundaries, and first listening evidence",
    action="Mute only that region with internal edge fades",
    budget="No new model calls; one deterministic render",
)
COMPLEMENT = PolicySpec(
    policy_id="removal.retained_complement",
    stage="removal",
    condition="Whole-file removal with a confirmed separable retained complement covering all protected sources",
    evidence="First original-source facts and quoted original instruction",
    action="Extract the positively identified retained source with the existing separator",
    budget="At most one original-source observation, one binding decision, and one separation",
)
MUSIC_QUERY = PolicySpec(
    policy_id="removal.source_binding",
    stage="removal",
    condition="First observation supports a more specific description of the same removal target",
    evidence="Existing first source observation; exact instruction and fact quotations",
    action="Change only the removal query before separation",
    budget="One persistent first binding; no new audio observation or retry decision",
)
VOCAL_RETENTION = PolicySpec(
    policy_id="removal.source_retention",
    stage="removal",
    condition="Explicitly retained sources with complete identity evidence and disjoint known regions",
    evidence="Original extraction instruction and first structured source observations",
    action="Extract each requested source and compose only its confirmed disjoint regions",
    budget="At most two source separations; no overlap summation or gain search",
)
SOURCE_SEPARATION = PolicySpec(
    policy_id="removal.source_separation",
    stage="removal",
    condition="No earlier direct-render or retained-source strategy was selected",
    evidence="The compiled removal plan and its original-source evidence",
    action="Execute the existing removal runner",
    budget="One runner invocation; its existing direct-silence decision remains available",
)
PARTICIPANT_INTERVALS = PolicySpec(
    policy_id="removal.participant_intervals",
    stage="removal",
    condition="An explicitly selected participant extraction has validated identity-linked intervals",
    evidence="Existing participant-extraction plan and first separated output",
    action="Keep only the selected intervals and skip residual-removal policies",
    budget="No additional separation or listening calls",
)
SOURCE_CORRECTION = PolicySpec(
    policy_id="removal.source_correction",
    stage="removal",
    condition="The same requested source remains with a more specific acoustic description and separability evidence",
    evidence="First original/residual observations, explicit tri-state facts, exact quotes, and unchanged execution scope",
    action="Choose either query refinement from original or additional removal from first residual",
    budget="One shared attempt: at most two first source observations, one review, and one separation; failures consume it",
)

POLICIES = (
    LOCAL_REGION,
    COMPLEMENT,
    MUSIC_QUERY,
    VOCAL_RETENTION,
    SOURCE_SEPARATION,
    PARTICIPANT_INTERVALS,
    SOURCE_CORRECTION,
)


def run_removal(ctx, plan, runner):
    """Select one primary strategy, then at most one evidence-bound correction."""
    current = LOCAL_REGION
    try:
        local = single_source_region.decide(ctx, plan)
        if local.get("eligible"):
            record_policy(ctx, current, "selected", reason=local.get("reason"))
            result = single_source_region.render(ctx, local)
            record_policy(result, current, "applied")
            return result
        record_policy(ctx, current, "not_applicable", reason=local.get("reason"))

        current = COMPLEMENT
        decision = retained_complement.decide(ctx, plan)
        ctx.params["removal_complement"] = decision
        if decision.get("eligible"):
            from audio_edit.tools.complementary_source import retain_sources

            record_policy(ctx, current, "selected", result=decision.get("status"))
            path, audit = retain_sources(ctx.input_audio, None, decision)
            ctx.params["removal_complement_execution"] = audit
            ctx.output_audio = path
            record_policy(ctx, current, "applied" if path else "retained")
            return ctx
        record_policy(ctx, current, "not_applicable", result=decision.get("status"))

        current = MUSIC_QUERY
        plan = music_source_binding.apply(ctx, plan)
        binding = ctx.params.get("single_music_query") or {}
        record_policy(
            ctx,
            current,
            "selected" if binding.get("eligible") else "retained" if binding else "not_applicable",
            result=binding.get("status"),
        )

        current = VOCAL_RETENTION
        retained = vocal_activity_retention.decide(ctx, plan)
        if retained.get("eligible"):
            record_policy(ctx, current, "selected", reason=retained.get("reason"))
            result = vocal_activity_retention.render(ctx, plan, retained, runner)
            record_policy(result, current, "applied")
            return result
        record_policy(ctx, current, "not_applicable", reason=retained.get("reason"))

        current = SOURCE_SEPARATION
        ctx = runner.run_remove(ctx, plan)
        record_policy(ctx, current, "applied")

        current = PARTICIPANT_INTERVALS
        if ctx.params.get("participant_extraction", {}).get("eligible"):
            from audio_edit.analyzers.participant_extraction import retain_selected_intervals

            result = retain_selected_intervals(ctx)
            record_policy(result, current, "applied")
            return result
        record_policy(ctx, current, "not_applicable")

        current = SOURCE_CORRECTION
        ctx = residual_query.apply(ctx, plan)
        audit = ctx.params.get("source_correction") or {}
        record_policy(
            ctx,
            current,
            audit.get("status", "retained"),
            action=audit.get("action"),
            reason=audit.get("reason"),
            new_SAM_calls=audit.get("new_SAM_calls", 0),
        )
        return ctx
    except Exception as exc:
        record_policy(ctx, current, "error", error=f"{type(exc).__name__}: {exc}")
        raise
