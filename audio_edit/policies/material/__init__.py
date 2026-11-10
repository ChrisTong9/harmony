"""Evidence-based cleanup of the first generated replacement material."""

from . import generated_instrument_projection, source_cleanup
from ..core import PolicySpec, record_policy

POLICIES = (
    PolicySpec(
        "material.unrequested_source",
        "material",
        "The first generated asset contains a specifically unrequested, separable source.",
        "Bound first facts confirm source identity, requested content, and safe separability.",
        "Remove one evidenced source from the new asset only, keeping its sample grid.",
        "One first observation and binding; at most one shared material correction action.",
    ),
    PolicySpec(
        "material.instrument_projection",
        "material",
        "A supported discrete-note instrument is requested and the isolated material has a wrong timbre.",
        "Existing first facts confirm pitched music with no protected extra source or continuous technique.",
        "Transcribe and render the first generated composition within the declared tool capabilities.",
        "One binding; at most one shared material correction action, with no regeneration.",
    ),
)


def clean_generated_material(ctx, plan, placement, asset):
    """One source cleanup, or one capability-bound projection, using first facts."""
    if not ctx.params.get("replacement_plan"):
        return asset
    spec = POLICIES[0]
    try:
        generated = source_cleanup.clean(ctx, plan, placement, asset)
        audit = ctx.params.get("generated_material_cleanup", [{}])[-1]
        record_policy(
            ctx,
            spec,
            audit.get("status", "retained"),
            subject=str(asset),
            changed=generated != asset,
            audit_key="generated_material_cleanup",
        )
        if generated != asset or audit.get("status") not in {
            "material_evidence_insufficient",
            "first_material_retained",
        }:
            return generated
        spec = POLICIES[1]
        generated = generated_instrument_projection.project(ctx, plan, placement, asset)
        audit = ctx.params.get("replacement_generated_instrument_projection", [{}])[-1]
        record_policy(
            ctx,
            spec,
            audit.get("status", "retained"),
            subject=str(asset),
            changed=generated != asset,
            audit_key="replacement_generated_instrument_projection",
        )
        return generated
    except Exception as exc:
        record_policy(ctx, spec, "error", subject=str(asset), error=f"{type(exc).__name__}: {exc}")
        raise
