"""Consume a first structured source review without requesting another review."""

from copy import deepcopy
from dataclasses import asdict


def bind(ctx, plan, analysis):
    """Compatibility hook: only a verified query-refinement decision can bind.

    A generic supported flag or matching source word is insufficient. The shared
    validator checks residual identity, specificity, protection, and exact scope.
    """
    from audio_edit.policies.removal.residual_query import validate_binding

    binding = ctx.params.get("source_query_first_binding")
    if not isinstance(binding, dict) or not ctx.output_audio:
        return plan
    response = binding.get("response") or {}
    try:
        reason = validate_binding(ctx, plan, binding, binding.get("facts") or {})
    except (KeyError, TypeError, ValueError, OSError):
        return plan
    if reason or response.get("action") != "refine_query":
        return plan
    revised = deepcopy(plan)
    revised.text_prompt = response["target_description"].strip()
    ctx.params["source_query_binding_audit"] = dict(
        status="first_fact_bound_query",
        original_plan=asdict(plan),
        execution_query=revised.text_prompt,
        first_response=deepcopy(response),
        first_facts=deepcopy(binding["facts"]),
        changed_fields=["text_prompt"],
        new_model_calls=0,
        original_plan_unchanged=True,
    )
    return revised
