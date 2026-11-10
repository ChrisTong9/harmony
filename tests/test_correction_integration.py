"""Routing and scope regressions with fixed observations and synthetic waveforms.

These checks exercise evidence consumption and waveform boundaries. They do not
measure an audio-language model's recognition or a separator's audio quality.
"""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from audio_edit.models import AudioEditContext
from audio_edit.plans.remove_sound_plan import RemoveSoundPlan, TimeSpan
from audio_edit.plans.temporal import ResolvedPlacement, TemporalConstraint
from audio_edit.policies.removal import residual_completion, residual_query, vocal_activity_query


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CorrectionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {"AUDIO_EDIT_EVIDENCE_DIR": str(self.root / "evidence")})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.rate = 8000
        t = np.arange(self.rate, dtype=np.float32) / self.rate
        self.original_samples = (0.2 * np.sin(2 * np.pi * 330 * t)).reshape(-1, 1)
        self.first_samples = (0.07 * np.sin(2 * np.pi * 330 * t)).reshape(-1, 1)
        self.candidate_samples = np.full_like(self.first_samples, -0.03)
        self.original = self.root / "original.wav"
        self.first = self.root / "first-residual.wav"
        self.candidate = self.root / "candidate.wav"
        sf.write(self.original, self.original_samples, self.rate, subtype="FLOAT")
        sf.write(self.first, self.first_samples, self.rate, subtype="FLOAT")
        sf.write(self.candidate, self.candidate_samples, self.rate, subtype="FLOAT")
        self.before_original = self.original.read_bytes()
        self.before_first = self.first.read_bytes()
        self.original_text = (
            "The mechanical keyboard makes crisp, irregular clicks. A person speaks throughout."
        )
        self.residual_text = (
            "The same crisp, irregular keyboard clicks remain beneath continuous speech."
        )
        self.response = {
            "supported": True,
            "action": "refine_query",
            "target_present": True,
            "same_target": True,
            "more_specific": True,
            "separable": True,
            "protection_preserved": True,
            "target_description": "crisp irregular mechanical keyboard clicks",
            "instruction_quote": "keyboard",
            "original_fact_quote": "The mechanical keyboard makes crisp, irregular clicks.",
            "residual_fact_quote": "The same crisp, irregular keyboard clicks remain",
            "protection_quote": "A person speaks throughout.",
            "preserved_sources": ["speech"],
            "reason": "The same observed target remains and has a more specific description.",
        }

    def context_plan(self, query="keyboard", *, timed=False):
        instruction = f"Remove the {query}, preserving the person speaking."
        ctx = AudioEditContext(instruction, str(self.original), output_audio=str(self.first))
        ctx.params["edit_listening_dialogue"] = {
            "operation": "remove_sound",
            "original_instruction": instruction,
            "status": "ready" if timed else "not_required",
            "selection": {
                "target": "named_source",
                "scope": "explicit_time" if timed else "whole_file",
                "occurrence": "unselected",
            },
        }
        if timed:
            plan = RemoveSoundPlan(
                "samaudio",
                "span",
                "residual",
                query,
                time_span=[TimeSpan(0.2, 0.4)],
                temporal=TemporalConstraint(kind="interval", start_time=0.2, end_time=0.4),
                temporal_status="resolved",
                placements=[ResolvedPlacement(0.2, 0.4)],
            )
        else:
            plan = RemoveSoundPlan("samaudio", "text", "residual", query)
        return ctx, plan

    def fact(self, path, role):
        text = self.original_text if role == "original" else self.residual_text
        observation = self.root / f"{role}-observation.json"
        observation.write_text(
            json.dumps(
                {
                    "input": {"path": str(path), "sha256": digest(path), "role": role},
                    "response": text,
                    "first_observation": True,
                    "sampling_temperature": 0,
                    "protocol": "neutral_sources_v1",
                }
            )
        )
        return {
            "audio_path": str(path),
            "audio_sha256": digest(path),
            "observation_path": str(observation),
            "observation_sha256": digest(observation),
            "text": text,
            "first_observation": True,
        }

    def binding(self, request, facts):
        return {
            "first_decision": True,
            "analysis_provider": "local_qwen",
            "facts": facts,
            "request": request,
            "response": deepcopy(self.response),
        }

    def separate(self, ctx, plan):
        ctx.output_audio = str(self.candidate)
        ctx.params.setdefault("separation_calls", []).append({"mock": True})
        return ctx

    @contextmanager
    def mocks(self):
        stack = ExitStack()
        facts = stack.enter_context(
            patch.object(residual_query, "first_fact", side_effect=self.fact)
        )
        binding = stack.enter_context(
            patch.object(residual_query, "first_binding", side_effect=self.binding)
        )
        separator = stack.enter_context(
            patch(
                "audio_edit.runners.samaudio_runner.SAMAudioRunner.run_remove",
                side_effect=self.separate,
            )
        )
        merge = residual_query.merge_scoped_audio
        stack.enter_context(
            patch.object(
                residual_query,
                "merge_scoped_audio",
                side_effect=lambda reference, candidate, windows: merge(
                    reference, candidate, windows, output_dir=self.root / "rendered"
                ),
            )
        )
        try:
            yield facts, binding, separator
        finally:
            stack.close()

    def assert_retained(self, ctx, separator):
        separator.assert_not_called()
        self.assertEqual(ctx.output_audio, str(self.first))
        self.assertEqual(self.first.read_bytes(), self.before_first)
        self.assertIn("source_correction", ctx.params)

    def test_unlisted_source_and_synonyms_can_use_the_same_correction(self):
        for query in ("keyboard", "typing", "key presses"):
            with self.subTest(query=query):
                ctx, plan = self.context_plan(query)
                self.response["instruction_quote"] = query
                with self.mocks() as (_, binding, separator):
                    residual_query.apply(ctx, plan)
                    separator.assert_called_once()
                    binding.assert_called_once()
                    self.assertNotEqual(ctx.output_audio, str(self.first))
                    self.assertEqual(self.original.read_bytes(), self.before_original)
                    self.assertEqual(self.first.read_bytes(), self.before_first)

    def test_siren_is_not_rejected_because_it_is_not_an_old_supported_category(self):
        ctx, plan = self.context_plan("siren")
        self.original_text = "A siren sweeps up and down while a person speaks."
        self.residual_text = "The same rising and falling siren remains behind the speech."
        self.response.update(
            target_description="rising and falling siren wail",
            instruction_quote="siren",
            original_fact_quote="A siren sweeps up and down",
            residual_fact_quote="The same rising and falling siren remains",
            protection_quote="a person speaks",
        )
        with self.mocks() as (_, _, separator):
            residual_query.apply(ctx, plan)
            separator.assert_called_once()

    def test_absent_uncertain_and_unprotected_target_keep_first_result(self):
        for field, value in (
            ("target_present", False),
            ("target_present", None),
            ("same_target", None),
            ("same_target", False),
            ("separable", None),
            ("protection_preserved", False),
            ("protection_preserved", None),
            ("more_specific", False),
        ):
            with self.subTest(field=field, value=value):
                ctx, plan = self.context_plan()
                original_value = self.response[field]
                self.response[field] = value
                with self.mocks() as (_, _, separator):
                    residual_query.apply(ctx, plan)
                    self.assert_retained(ctx, separator)
                    self.response[field] = original_value

    def test_unquoted_claim_does_not_authorize_a_correction(self):
        ctx, plan = self.context_plan()
        self.response["residual_fact_quote"] = "A target that was never observed"
        with self.mocks() as (_, _, separator):
            residual_query.apply(ctx, plan)
            self.assert_retained(ctx, separator)

    def test_fact_text_must_match_the_saved_first_observation(self):
        ctx, plan = self.context_plan()
        with self.mocks() as (facts, _, separator):

            def inconsistent_fact(path, role):
                item = self.fact(path, role)
                if role == "residual":
                    observation = Path(item["observation_path"])
                    saved = json.loads(observation.read_text())
                    saved["response"] = "Only the protected speech remains."
                    observation.write_text(json.dumps(saved))
                    item["observation_sha256"] = digest(observation)
                return item

            facts.side_effect = inconsistent_fact
            residual_query.apply(ctx, plan)
            self.assert_retained(ctx, separator)

    def test_ambiguous_whole_file_scope_is_not_treated_as_resolved(self):
        for extra in (
            {"start_time": 0.2, "end_time": 0.4},
            {"relation": "after", "reference_event": "door closes"},
            {"offset_seconds": 0.5},
            {"count": 1, "occurrence": "last"},
        ):
            with self.subTest(extra=extra):
                ctx, plan = self.context_plan()
                plan.temporal = TemporalConstraint(kind="unspecified", **extra)
                with self.mocks() as (facts, binding, separator):
                    residual_query.apply(ctx, plan)
                    facts.assert_not_called()
                    binding.assert_not_called()
                    self.assert_retained(ctx, separator)

    def test_invalid_candidate_grid_retains_original_result_without_retry(self):
        ctx, plan = self.context_plan(timed=True)
        sf.write(self.candidate, self.candidate_samples[:-10], self.rate, subtype="FLOAT")
        with self.mocks() as (_, binding, separator):
            residual_query.apply(ctx, plan)
            residual_query.apply(ctx, plan)
            separator.assert_called_once()
            binding.assert_called_once()
            self.assertEqual(ctx.output_audio, str(self.first))
            self.assertEqual(self.first.read_bytes(), self.before_first)

    def test_exhausted_budget_prevents_observations_and_separation(self):
        ctx, plan = self.context_plan()
        ctx.params["correction_budget"] = {"removal_correction": 0}
        with self.mocks() as (facts, binding, separator):
            residual_query.apply(ctx, plan)
            facts.assert_not_called()
            binding.assert_not_called()
            self.assert_retained(ctx, separator)

    def test_actions_use_different_inputs_but_preserve_scope_and_first_output(self):
        for action in ("refine_query", "remove_residual"):
            with self.subTest(action=action):
                ctx, plan = self.context_plan(timed=True)
                before_plan = asdict(plan)
                self.response["action"] = action
                with self.mocks() as (_, _, separator):
                    seen = []

                    def capture(child, derived):
                        seen.append((child.input_audio, asdict(derived)))
                        return self.separate(child, derived)

                    separator.side_effect = capture
                    residual_query.apply(ctx, plan)
                    separator.assert_called_once()
                    expected_input = self.original if action == "refine_query" else self.first
                    self.assertEqual(Path(seen[0][0]), expected_input)
                    for field in ("time_span", "placements", "temporal", "result_mode"):
                        self.assertEqual(seen[0][1][field], before_plan[field])
                    self.assertEqual(asdict(plan), before_plan)
                    output, rate = sf.read(ctx.output_audio, always_2d=True, dtype="float32")
                    self.assertEqual(rate, self.rate)
                    self.assertEqual(output.shape, self.first_samples.shape)
                    np.testing.assert_array_equal(output[:1600], self.first_samples[:1600])
                    np.testing.assert_array_equal(output[3200:], self.first_samples[3200:])
                    self.assertFalse(
                        np.array_equal(output[1800:3000], self.first_samples[1800:3000])
                    )
                    self.assertEqual(self.first.read_bytes(), self.before_first)

    def test_old_entrypoints_cannot_repeat_a_correction(self):
        ctx, plan = self.context_plan()
        with self.mocks() as (facts, binding, separator):
            residual_query.apply(ctx, plan)
            vocal_activity_query.apply(ctx, plan)
            residual_completion.apply(ctx, plan)
            residual_query.apply(ctx, plan)
            self.assertEqual(facts.call_count, 2)
            binding.assert_called_once()
            separator.assert_called_once()

    def test_persisted_failed_execution_claim_prevents_a_fresh_context_retry(self):
        first_ctx, plan = self.context_plan()
        second_ctx, _ = self.context_plan()
        with self.mocks() as (_, _, separator):
            separator.side_effect = RuntimeError("Synthetic separator failure")
            residual_query.apply(first_ctx, plan)
            residual_query.apply(second_ctx, plan)
            separator.assert_called_once()
            self.assertEqual(first_ctx.output_audio, str(self.first))
            self.assertEqual(second_ctx.output_audio, str(self.first))
            self.assertEqual(self.first.read_bytes(), self.before_first)

    def test_first_negative_binding_is_persisted_without_a_second_model_call(self):
        request = {
            "original_instruction": "Remove the keyboard",
            "first_original_facts": self.original_text,
            "first_residual_facts": "Only protected speech remains.",
        }
        answer = dict(self.response, supported=False, action="keep", target_present=False)
        result = Mock()
        result.choices = [
            Mock(finish_reason="stop", message=Mock(refusal=None, content=json.dumps(answer)))
        ]
        result.model_dump.return_value = {"choices": [{"message": {"content": json.dumps(answer)}}]}
        analyzer = Mock(model="test-audio-model")
        analyzer.client.chat.completions.create.return_value = result
        with patch.object(residual_query, "local_analyzer", return_value=analyzer) as configure:
            first = residual_query.first_binding(request, {})
            second = residual_query.first_binding(request, {})
        self.assertFalse(first["response"]["supported"])
        self.assertEqual(first["response"], second["response"])
        configure.assert_called_once()
        analyzer.client.chat.completions.create.assert_called_once()

    def test_unanswered_observation_claim_is_not_reissued(self):
        cache = residual_query.root() / "first_source_query_inventory"
        cache.mkdir(parents=True)
        (cache / (digest(self.original) + ".claim.json")).write_text("{}")
        with patch.object(residual_query, "local_analyzer") as analyzer:
            self.assertIsNone(residual_query.first_fact(self.original, "original"))
            self.assertIsNone(residual_query.first_fact(self.original, "original"))
        analyzer.assert_not_called()

    def test_failed_execution_retains_first_output_and_consumes_attempt(self):
        ctx, plan = self.context_plan()
        with self.mocks() as (facts, binding, separator):
            separator.side_effect = RuntimeError("Synthetic separator failure")
            residual_query.apply(ctx, plan)
            vocal_activity_query.apply(ctx, plan)
            residual_query.apply(ctx, plan)
            self.assertEqual(ctx.output_audio, str(self.first))
            self.assertEqual(facts.call_count, 2)
            binding.assert_called_once()
            separator.assert_called_once()
            self.assertEqual(self.first.read_bytes(), self.before_first)


if __name__ == "__main__":
    unittest.main()
