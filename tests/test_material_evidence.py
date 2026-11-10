"""CPU-only evidence, ownership, budget, and timeline regressions; no model inference."""

from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from audio_edit.models import AudioEditContext
from audio_edit.plans.remove_sound_plan import RemoveSoundPlan, TimeSpan
from audio_edit.plans.temporal import ResolvedPlacement
from audio_edit.policies.material import source_cleanup, generated_instrument_projection
from audio_edit.analyzers import replace_music_residual


class MaterialEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old_cwd = Path.cwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, self.old_cwd)
        self.asset = str(Path("generated.wav").resolve())
        self.original = str(Path("original.wav").resolve())
        sf.write(self.asset, np.full(160, 0.2, dtype=np.float32), 16000, subtype="FLOAT")
        sf.write(self.original, np.full(160, 0.3, dtype=np.float32), 16000, subtype="FLOAT")
        self.ctx = AudioEditContext("Replace engine noise with rain without a siren", self.original)
        self.ctx.params["replacement_plan"] = dict(
            user_prompt=self.ctx.user_prompt,
            source_sound="engine noise",
            target_sound="rain without a siren",
        )
        self.plan = SimpleNamespace(is_speech=False)
        self.placement = {
            "shared_window": {"start_time": 0, "end_time": 0.01},
            "generator": "audio",
        }
        self.text = "Steady rain and a separate rising siren are audible as distinct sources."
        digest = source_cleanup.sha(self.asset)
        self.ctx.params["replacement_material_first_facts"] = {
            digest: dict(audio_sha256=digest, text=self.text, first_observation=True)
        }
        self.answer = {
            k: True
            for k in (
                "unrequested_source_present",
                "requested_source_present",
                "unrequested_by_instruction",
                "same_source_identity",
                "separable_from_requested",
                "protected_sources_preserved",
            )
        }
        self.answer.update(
            cleanup_query="separate rising siren",
            request_quote="without a siren",
            unexpected_quote="separate rising siren",
            requested_quote="Steady rain",
            separability_quote="distinct sources",
            reason="Keep rain while removing the siren.",
        )

    def llm(self, answer):
        llm = Mock(model="mock", backend="openai")
        llm.client.with_options.return_value = llm.client
        llm.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(answer)))]
        )
        return llm

    def decide(self, answer=None):
        return source_cleanup.decide(
            self.ctx,
            self.plan,
            self.placement,
            self.asset,
            llm=self.llm(self.answer if answer is None else answer),
        )

    def test_unlisted_environmental_source_and_synonym_use_general_cleanup(self):
        self.ctx.params["replacement_plan"]["target_sound"] = "precipitation without an alarm"
        self.assertTrue(self.decide()["eligible"])
        self.assertEqual(
            self.ctx.params["replacement_material_first_facts"][source_cleanup.sha(self.asset)][
                "text"
            ],
            self.text,
        )

    def test_absent_uncertain_and_protected_sources_do_not_trigger(self):
        for field, value in (
            ("unrequested_source_present", False),
            ("same_source_identity", None),
            ("separable_from_requested", None),
            ("protected_sources_preserved", False),
            ("requested_source_present", False),
        ):
            with self.subTest(field=field):
                self.ctx.params.pop("generated_material_decisions", None)
                answer = dict(self.answer, **{field: value})
                self.assertFalse(self.decide(answer)["eligible"])

    def test_unbound_quote_or_editing_command_rejected(self):
        for field, value in (
            ("unexpected_quote", "not in the observation"),
            ("cleanup_query", "remove everything"),
        ):
            self.ctx.params.pop("generated_material_decisions", None)
            self.assertFalse(self.decide(dict(self.answer, **{field: value}))["eligible"])

    def test_original_path_is_never_accepted_as_generated_material(self):
        result = source_cleanup.decide(
            self.ctx, self.plan, self.placement, self.original, llm=self.llm(self.answer)
        )
        self.assertFalse(result["eligible"])
        self.assertIn("aliases", result["error"])

    def test_budget_exhaustion_skips_observation_and_binding(self):
        self.ctx.params["correction_budget"] = {"generated_material": 0}
        with patch.object(source_cleanup, "decide") as decide:
            self.assertEqual(
                source_cleanup.clean(self.ctx, self.plan, self.placement, self.asset), self.asset
            )
        decide.assert_not_called()

    def test_cleanup_touches_only_asset_and_consumes_one_attempt(self):
        first_hash, original_hash = (
            source_cleanup.sha(self.asset),
            source_cleanup.sha(self.original),
        )
        corrected = str(Path("separated.wav").resolve())
        sf.write(corrected, np.full(160, 0.1, dtype=np.float32), 16000, subtype="FLOAT")
        seen = []

        def run(child, plan):
            seen.append((child.input_audio, plan.text_prompt))
            child.output_audio = corrected
            return child

        with (
            patch.object(
                source_cleanup,
                "decide",
                return_value=dict(
                    eligible=True, status="unrequested_source_confirmed", sam_query="rising siren"
                ),
            ),
            patch("audio_edit.runners.samaudio_runner.SAMAudioRunner") as runner,
        ):
            runner.return_value.run_remove.side_effect = run
            result = source_cleanup.clean(self.ctx, self.plan, self.placement, self.asset)
            repeated = source_cleanup.clean(self.ctx, self.plan, self.placement, self.asset)
        self.assertNotEqual(result, self.asset)
        self.assertEqual(repeated, self.asset)
        self.assertEqual(seen, [(self.asset, "rising siren")])
        self.assertEqual(source_cleanup.sha(self.asset), first_hash)
        self.assertEqual(source_cleanup.sha(self.original), original_hash)

    def test_all_zero_or_wrong_grid_retains_first_asset_without_retry(self):
        for length in (160, 159):
            self.ctx.params.pop("correction_claims", None)
            bad = str(Path("bad.wav").resolve())
            sf.write(bad, np.zeros(length, dtype=np.float32), 16000, subtype="FLOAT")
            with (
                patch.object(
                    source_cleanup,
                    "decide",
                    return_value=dict(eligible=True, sam_query="rising siren"),
                ),
                patch("audio_edit.runners.samaudio_runner.SAMAudioRunner") as runner,
            ):
                runner.return_value.run_remove.return_value = AudioEditContext("", output_audio=bad)
                self.assertEqual(
                    source_cleanup.clean(self.ctx, self.plan, self.placement, self.asset),
                    self.asset,
                )
                self.assertEqual(
                    source_cleanup.clean(self.ctx, self.plan, self.placement, self.asset),
                    self.asset,
                )
                runner.return_value.run_remove.assert_called_once()

    def test_first_binding_not_repeated(self):
        llm = self.llm(self.answer)
        self.assertTrue(
            source_cleanup.decide(self.ctx, self.plan, self.placement, self.asset, llm=llm)[
                "eligible"
            ]
        )
        self.assertFalse(
            source_cleanup.decide(self.ctx, self.plan, self.placement, self.asset, llm=llm)[
                "eligible"
            ]
        )
        llm.client.chat.completions.create.assert_called_once()

    def test_projection_capability_table_does_not_claim_all_instruments(self):
        self.assertEqual(
            generated_instrument_projection.SUPPORTED_PROGRAMS,
            {"piano": 0, "violin": 40, "harp": 46},
        )
        self.assertNotIn("siren", generated_instrument_projection.SUPPORTED_PROGRAMS)
        rejected = generated_instrument_projection.decide(
            self.ctx, self.plan, self.placement, self.original, llm=self.llm({})
        )
        self.assertEqual(rejected["status"], "original_or_retained_audio_cannot_be_projected")

    def test_projection_requires_positive_isolation_and_supported_discrete_notes(self):
        self.ctx.params["replacement_plan"].update(
            user_prompt="Replace the sound with a fiddle", target_sound="fiddle"
        )
        text = "Only a piano is audible, without a violin or other sources."
        self.ctx.params["replacement_material_first_facts"][source_cleanup.sha(self.asset)][
            "text"
        ] = text
        answer = dict(
            wrong_timbre_present=True,
            requested_instrument_present=False,
            isolated_pitched_music=True,
            protected_extra_sources_present=False,
            continuous_technique_required=False,
            requested_instrument="violin",
            request_quote="a fiddle",
            wrong_material_quote="Only a piano",
            isolation_quote="without a violin or other sources",
            reason="Discrete music.",
        )
        accepted = generated_instrument_projection.decide(
            self.ctx, self.plan, self.placement, self.asset, llm=self.llm(answer)
        )
        self.assertTrue(accepted["eligible"])
        self.assertEqual(accepted["program"], 40)
        for field, value in (
            ("requested_instrument", "siren"),
            ("protected_extra_sources_present", None),
            ("isolated_pitched_music", None),
            ("requested_instrument_present", None),
            ("continuous_technique_required", True),
        ):
            with self.subTest(field=field):
                self.ctx.params.pop("material_projection_decisions", None)
                self.assertFalse(
                    generated_instrument_projection.decide(
                        self.ctx,
                        self.plan,
                        self.placement,
                        self.asset,
                        llm=self.llm(dict(answer, **{field: value})),
                    )["eligible"]
                )


class ReplacementResidualTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old_cwd = Path.cwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, self.old_cwd)
        self.paths = {
            key: str(Path(key + ".wav").resolve())
            for key in ("original", "residual", "mix", "corrected")
        }
        for key, value in (("original", 0.4), ("residual", 0.2), ("mix", 0.3), ("corrected", 0.1)):
            sf.write(
                self.paths[key], np.full(16000, value, dtype=np.float32), 16000, subtype="FLOAT"
            )
        self.removal = RemoveSoundPlan(
            "samaudio",
            "span",
            "residual",
            "keyboard typing",
            time_span=[TimeSpan(0.25, 0.75)],
            temporal_status="resolved",
            placements=[ResolvedPlacement(0.25, 0.75)],
        )
        self.plan = SimpleNamespace(
            user_prompt="Replace typing with rain", remove_plan=self.removal
        )
        self.ctx = AudioEditContext(
            self.plan.user_prompt, self.paths["residual"], self.paths["mix"]
        )
        request = dict(input_audio=self.paths["original"], plan=asdict(self.removal))
        result = dict(output_audio=self.paths["residual"])
        Path("request.json").write_text(json.dumps(request))
        Path("response.json").write_text(json.dumps(result))
        self.ctx.params.update(
            separation_calls=[
                dict(request="request.json", response="response.json", result=result)
            ],
            replacement_source_facts=dict(
                first_observation=True,
                audio_sha256=source_cleanup.sha(self.paths["original"]),
                text="Keyboard and speech",
            ),
            mix_audit=[
                dict(
                    code="timeline_placement",
                    timeline_op="overlay",
                    headroom_scale=1,
                    original_gain=1,
                    headroom_policy="no_master_normalization",
                    actual_start=0.25,
                    actual_end=0.75,
                ),
                dict(
                    code="original_timeline_mapping",
                    original_samples=16000,
                    output_samples=16000,
                    segments=[dict(original_start=0, original_end=16000, output_start=0)],
                ),
            ],
        )

    def apply(self):
        return replace_music_residual.apply(
            self.ctx, self.plan, self.paths["original"], self.plan.user_prompt
        )

    def test_unlisted_source_correction_preserves_window_and_first_generated_layer(self):
        hashes = {k: source_cleanup.sha(v) for k, v in self.paths.items()}

        def correction(child, plan):
            self.assertEqual(child.input_audio, self.paths["original"])
            self.assertEqual(child.output_audio, self.paths["residual"])
            self.assertEqual(asdict(plan), asdict(self.removal))
            child.output_audio = self.paths["corrected"]
            child.params["source_correction"] = {"status": "applied"}
            return child

        with patch.object(replace_music_residual.residual_query, "apply", side_effect=correction):
            result = self.apply()
        y, _ = sf.read(result.output_audio, dtype="float32")
        before, _ = sf.read(self.paths["mix"], dtype="float32")
        np.testing.assert_array_equal(y[:4000], before[:4000])
        np.testing.assert_array_equal(y[12000:], before[12000:])
        np.testing.assert_allclose(y[4000:12000], 0.2, atol=1e-7)
        self.assertEqual(hashes, {k: source_cleanup.sha(v) for k, v in self.paths.items()})

    def test_previous_correction_or_budget_exhaustion_skips_shared_review(self):
        for changes in (
            {"replacement_residual_correction": {"adopted": True}},
            {"correction_budget": {"removal_correction": 0}},
        ):
            original = deepcopy(self.ctx.params)
            self.ctx.params.update(changes)
            with patch.object(replace_music_residual.residual_query, "apply") as correction:
                self.assertEqual(self.apply().output_audio, self.paths["mix"])
            correction.assert_not_called()
            self.ctx.params = original

    def test_scaled_mix_fails_closed_before_any_review(self):
        self.ctx.params["mix_audit"][0]["headroom_scale"] = 0.8
        with patch.object(replace_music_residual.residual_query, "apply") as correction:
            self.assertEqual(self.apply().output_audio, self.paths["mix"])
        correction.assert_not_called()
        self.assertIn("without scaling", self.ctx.params["replacement_source_correction"]["error"])


if __name__ == "__main__":
    unittest.main()
