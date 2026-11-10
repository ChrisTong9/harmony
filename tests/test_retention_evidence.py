"""Evidence routing and sample-range checks; these do not measure model quality."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import shutil

import numpy as np
import soundfile as sf

from audio_edit.analyzers.removal_focus import file_sha256
from audio_edit.models import AudioEditContext
from audio_edit.plans.remove_sound_plan import RemoveSoundPlan, TimeSpan
from audio_edit.plans.temporal import TemporalConstraint, ResolvedPlacement
from audio_edit.policies.removal import (
    music_source_binding,
    retained_complement,
    single_source_region,
    vocal_activity_retention,
)


class OriginalEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.audio = self.folder / "original.wav"
        self.wave = np.linspace(-0.2, 0.2, 3000, dtype=np.float32)[:, None]
        sf.write(self.audio, self.wave, 1000, subtype="FLOAT")
        self.ctx = AudioEditContext(
            "Remove the keyboard while retaining the conversation", str(self.audio)
        )
        self.ctx.params["edit_listening_dialogue"] = dict(
            operation="remove_sound",
            original_instruction=self.ctx.user_prompt,
            status="not_required",
            selection=dict(target="named_source", scope="whole_file", occurrence="unselected"),
        )
        self.plan = RemoveSoundPlan("samaudio", "text", "residual", "keyboard")
        self.row = dict(
            window_index=0,
            target_present=True,
            target_identity_confirmed=True,
            target_is_single_source=True,
            inventory_complete=True,
            separable=True,
            only_target=False,
            other_sounds=["conversation"],
            evidence="Rapid mechanical key clicks overlap a clearly distinct conversation.",
        )
        self.install_facts()

    def install_facts(self):
        self.ctx.params["removal_source_facts"] = dict(
            audio_sha256=file_sha256(self.audio),
            first_observation=True,
            origin="first_original_source_observation",
            target_sound=self.plan.text_prompt,
            original_instruction=self.ctx.user_prompt,
            media_duration=3.0,
            assessment_windows=[dict(window_index=0, start_time=0.0, end_time=3.0)],
            text=json.dumps(dict(windows=[self.row])),
        )

    def complement_answer(self):
        return dict(
            use_complement=True,
            retained_source="conversation",
            instruction_quote="Remove the keyboard",
            source_fact_quote=self.row["evidence"],
            target_identity_confirmed=True,
            retained_covers_all_others=True,
            target_distinct_from_retained=True,
            separable=True,
            reason="Complete inventory",
        )

    def test_unlisted_keyboard_complement_requires_complete_inventory(self):
        with patch.object(
            retained_complement, "_request", return_value=self.complement_answer()
        ) as bind:
            decision = retained_complement.decide(self.ctx, self.plan, llm=Mock())
        self.assertTrue(decision["eligible"])
        self.assertEqual(decision["retained_source"], "conversation")
        bind.assert_called_once()

    def test_unknown_identity_absent_target_and_protection_remain_ineligible(self):
        for key, value in [
            ("target_present", False),
            ("target_identity_confirmed", None),
            ("inventory_complete", None),
            ("separable", False),
        ]:
            with self.subTest(key=key):
                original = self.row[key]
                self.row[key] = value
                self.install_facts()
                self.ctx.params.pop("retained_complement_attempt", None)
                self.ctx.params.pop("correction_claims", None)
                with patch.object(retained_complement, "_request") as bind:
                    decision = retained_complement.decide(self.ctx, self.plan, llm=Mock())
                self.assertFalse(decision["eligible"])
                bind.assert_not_called()
                self.row[key] = original

    def test_incomplete_retained_set_and_unknown_verdict_do_not_discard_other_sources(self):
        for field in ("retained_covers_all_others", "target_distinct_from_retained", "separable"):
            with self.subTest(field=field):
                self.ctx.params.pop("retained_complement_attempt", None)
                self.ctx.params.pop("correction_claims", None)
                answer = self.complement_answer()
                answer[field] = None
                with patch.object(retained_complement, "_request", return_value=answer):
                    self.assertFalse(
                        retained_complement.decide(self.ctx, self.plan, llm=Mock())["eligible"]
                    )

    def test_budget_exhaustion_and_failed_attempt_do_not_issue_binding_again(self):
        self.ctx.params["correction_budget"] = {"retention_strategy": 0}
        with patch.object(retained_complement, "_request") as bind:
            self.assertFalse(
                retained_complement.decide(self.ctx, self.plan, llm=Mock())["eligible"]
            )
        bind.assert_not_called()
        self.ctx.params.pop("correction_budget")
        with patch.object(
            retained_complement, "_request", side_effect=RuntimeError("offline")
        ) as bind:
            for _ in range(2):
                self.assertFalse(
                    retained_complement.decide(self.ctx, self.plan, llm=Mock())["eligible"]
                )
        bind.assert_called_once()

    def test_first_decision_is_not_reused_for_a_different_request(self):
        with patch.object(
            retained_complement, "_request", return_value=self.complement_answer()
        ) as bind:
            self.assertTrue(retained_complement.decide(self.ctx, self.plan, llm=Mock())["eligible"])
            self.ctx.user_prompt = "Remove the conversation"
            self.ctx.params["edit_listening_dialogue"]["original_instruction"] = (
                self.ctx.user_prompt
            )
            changed = retained_complement.decide(self.ctx, self.plan, llm=Mock())
        self.assertFalse(changed["eligible"])
        self.assertEqual(changed["status"], "original_path_retained_changed_attempt_context")
        bind.assert_called_once()

    def test_first_observation_failure_is_recorded_and_has_no_transport_retry(self):
        self.ctx.params.pop("removal_source_facts")
        observer = Mock()
        initial_client = observer.client
        observer.analyze_removal.side_effect = RuntimeError("first observation failed")
        with patch(
            "audio_edit.analyzers.qwen_audio_analyzer.QwenAudioAnalyzer", return_value=observer
        ):
            first = retained_complement.decide(self.ctx, self.plan, llm=Mock())
            second = retained_complement.decide(self.ctx, self.plan, llm=Mock())
        initial_client.with_options.assert_called_once_with(max_retries=0)
        observer.analyze_removal.assert_called_once()
        self.assertEqual(first["new_source_queries"], 1)
        self.assertEqual(first, second)
        self.assertFalse(first["eligible"])

    def test_replacement_complement_uses_the_same_generic_evidence_gate(self):
        from audio_edit.plans.music_backing import decide_backing

        self.ctx.user_prompt = "Replace the keyboard with rainfall, retaining the conversation"
        self.install_facts()
        self.ctx.params["replacement_source_facts"] = self.ctx.params.pop("removal_source_facts")
        removal = deepcopy(self.plan)
        removal.temporal_status = "resolved"
        removal.placements = [ResolvedPlacement(0, 3)]
        plan = SimpleNamespace(
            remove_plan=removal,
            source_sound="keyboard",
            target_sound="rainfall",
            add_plan=SimpleNamespace(
                intent=dict(
                    edits=[
                        dict(
                            generator="audio",
                            audio_reference=None,
                            replacement_material=dict(mode="independent_texture"),
                            timeline_op="overlay",
                            placement=dict(kind="cover"),
                            shared_window=dict(start_time=0, end_time=3),
                        )
                    ]
                )
            ),
        )
        answer = self.complement_answer()
        answer["instruction_quote"] = "Replace the keyboard with rainfall"
        with patch.object(retained_complement, "_request", return_value=answer) as bind:
            result = decide_backing(self.ctx, plan, 3, llm=Mock())
            repeated = decide_backing(self.ctx, plan, 3, llm=Mock())
        self.assertTrue(result["eligible"])
        self.assertEqual(result["retained_source"], "conversation")
        self.assertEqual(repeated, result)
        bind.assert_called_once()

    def test_unresolved_or_disguised_timing_and_stale_facts_are_rejected(self):
        self.plan.temporal = TemporalConstraint(offset_seconds=1)
        self.assertFalse(retained_complement.candidate(self.ctx, self.plan))
        self.plan.temporal = None
        self.ctx.params["edit_listening_dialogue"]["status"] = "unresolved"
        self.assertFalse(retained_complement.candidate(self.ctx, self.plan))
        self.ctx.params["edit_listening_dialogue"]["status"] = "not_required"
        self.ctx.params["removal_source_facts"]["assessment_windows"][0]["end_time"] = 2
        self.assertIsNone(
            retained_complement.bound_observation(
                self.ctx, self.plan, self.ctx.params["removal_source_facts"]
            )
        )

    def test_generic_source_binding_uses_acoustic_synonym_without_changing_scope(self):
        answer = self.complement_answer()
        answer["use_complement"] = False
        with patch.object(retained_complement, "_request", return_value=answer):
            self.ctx.params["removal_complement"] = retained_complement.decide(
                self.ctx, self.plan, llm=Mock()
            )
        query_answer = dict(
            supported=True,
            source_phrase="Rapid mechanical key clicks",
            instruction_quote="Remove the keyboard",
            source_fact_quote=self.row["evidence"],
            reason="The same keyboard has a more specific heard description",
            target_identity_confirmed=True,
            covers_complete_target=True,
            protected_sources_excluded=True,
            more_specific=True,
        )
        with patch.object(
            music_source_binding, "first_binding", return_value=dict(response=query_answer)
        ) as bind:
            changed = music_source_binding.apply(self.ctx, self.plan, llm=Mock())
            repeated = music_source_binding.apply(self.ctx, self.plan, llm=Mock())
        self.assertEqual(changed.text_prompt, "Rapid mechanical key clicks")
        original_fields, changed_fields = asdict(self.plan), asdict(changed)
        original_fields.pop("text_prompt")
        changed_fields.pop("text_prompt")
        self.assertEqual(original_fields, changed_fields)
        self.assertIs(repeated, self.plan)
        bind.assert_called_once()


class RegionEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.audio = self.root / "original.wav"
        self.wave = np.linspace(-0.4, 0.4, 3000, dtype=np.float32)[:, None]
        sf.write(self.audio, self.wave, 1000, subtype="FLOAT")

    def local_context(self, answer):
        ctx = AudioEditContext("Remove the siren event", str(self.audio))
        plan = RemoveSoundPlan(
            "samaudio",
            "span",
            "residual",
            "siren",
            time_span=[TimeSpan(1, 2)],
            temporal_status="approximate",
            temporal=TemporalConstraint(kind="event", reference_event="alarm1"),
            placements=[ResolvedPlacement(1, 2, event_id="alarm1", approximate=True)],
        )
        row = dict(
            target_sound="siren",
            start_time=1,
            end_time=2,
            target_present=True,
            target_identity_confirmed=True,
            only_target=True,
            other_sounds=[],
            evidence="Isolated rising alarm tone.",
        )
        observation = dict(
            evidence_source="qwen_observation",
            media_duration=3.0,
            audio_evidence=dict(sha256=file_sha256(self.audio)),
            source_assessments=[row],
            events=[
                dict(
                    event_id="alarm1",
                    start_time=1,
                    end_time=2,
                    event="siren",
                    question_ids=["identity", "timing"],
                    timing_source="qwen_observation",
                )
            ],
            answers=[dict(question_id="timing", status="answered", answer=answer)],
        )
        current = deepcopy(observation)
        current["edit_listening"] = dict(
            status="ready",
            requirements=[
                dict(id="identity", focus="target", required_fields=["identity"]),
                dict(id="timing", focus="timing", required_fields=["interval"]),
            ],
        )
        ctx.params["removal_perception"] = dict(analysis=current)
        ctx.params["edit_listening_dialogue"] = dict(
            operation="remove_sound",
            status="ready",
            original_instruction=ctx.user_prompt,
            turns=[dict(action="qwen", audio_source="original", analysis=observation)],
        )
        return ctx, plan

    def test_structured_isolation_accepts_synonymous_observation_text(self):
        for answer in (
            "A clean alarm sweep occupies this event.",
            "The lone siren rises then stops.",
        ):
            ctx, plan = self.local_context(answer)
            self.assertTrue(single_source_region.decide(ctx, plan)["eligible"])

    def test_unknown_and_overlapping_content_block_mute_even_with_old_magic_phrase(self):
        for mutation in (
            dict(only_target=None),
            dict(target_present=False),
            dict(only_target=False, other_sounds=["quiet footsteps"]),
        ):
            ctx, plan = self.local_context("no other sounds overlapping it")
            for analysis in (
                ctx.params["removal_perception"]["analysis"],
                ctx.params["edit_listening_dialogue"]["turns"][0]["analysis"],
            ):
                analysis["source_assessments"][0].update(mutation)
            self.assertFalse(single_source_region.decide(ctx, plan)["eligible"])

    def test_local_mute_requires_positive_identity_even_when_isolation_is_claimed(self):
        for value in (None, False, "missing"):
            with self.subTest(identity=value):
                ctx, plan = self.local_context("The alarm is alone here.")
                for analysis in (
                    ctx.params["removal_perception"]["analysis"],
                    ctx.params["edit_listening_dialogue"]["turns"][0]["analysis"],
                ):
                    row = analysis["source_assessments"][0]
                    if value == "missing":
                        row.pop("target_identity_confirmed")
                    else:
                        row["target_identity_confirmed"] = value
                self.assertFalse(single_source_region.decide(ctx, plan)["eligible"])

    def test_primary_silence_cannot_bypass_unknown_identity(self):
        from audio_edit.analyzers.edit_listening import source_evidence
        from audio_edit.analyzers.removal_focus import silence_decision

        for value in (True, False, None, "missing"):
            with self.subTest(identity=value):
                ctx, plan = self.local_context("An alarm occupies the selected interval.")
                plan.temporal_status = "resolved"
                analysis = ctx.params["removal_perception"]["analysis"]
                row = analysis["source_assessments"][0]
                if value == "missing":
                    row.pop("target_identity_confirmed")
                else:
                    row["target_identity_confirmed"] = value
                plan.removal_evidence = source_evidence(analysis, "siren", "qwen_directed_removal")
                decision = silence_decision(plan, str(self.audio), 3.0)
                self.assertEqual(decision["eligible"], value is True)

    def test_overlapping_other_source_blocks_both_local_and_primary_silence(self):
        from audio_edit.analyzers.edit_listening import source_evidence
        from audio_edit.analyzers.removal_focus import silence_decision

        ctx, plan = self.local_context("An alarm occupies the selected interval.")
        plan.temporal_status = "resolved"
        for analysis in (
            ctx.params["removal_perception"]["analysis"],
            ctx.params["edit_listening_dialogue"]["turns"][0]["analysis"],
        ):
            other = deepcopy(analysis["source_assessments"][0])
            other.update(
                target_sound="quiet footsteps",
                start_time=1.25,
                end_time=1.75,
                evidence="Footsteps are also audible in the middle of this interval.",
            )
            analysis["source_assessments"].append(other)
        self.assertFalse(single_source_region.decide(ctx, plan)["eligible"])
        analysis = ctx.params["removal_perception"]["analysis"]
        plan.removal_evidence = source_evidence(analysis, "siren", "qwen_directed_removal")
        self.assertFalse(silence_decision(plan, str(self.audio), 3.0)["eligible"])

    def test_overlapping_negative_window_is_not_ignored_by_sole_source_gate(self):
        from audio_edit.analyzers.removal_focus import sole_source_decision

        row = dict(
            target_present=True,
            target_identity_confirmed=True,
            only_target=True,
            other_sounds=[],
            evidence="The alarm occupies the interval.",
        )
        evidence = dict(
            source="qwen_directed_removal",
            target_sound="siren",
            audio=dict(sha256=file_sha256(self.audio)),
            windows=[
                dict(start_time=1.0, end_time=2.0, observation=row),
                dict(
                    start_time=1.25,
                    end_time=1.75,
                    observation=dict(row, only_target=False, other_sounds=["quiet footsteps"]),
                ),
            ],
        )
        decision = sole_source_decision(
            evidence, str(self.audio), 3.0, [(1.0, 2.0)], "siren", source="qwen_directed_removal"
        )
        self.assertFalse(decision["eligible"])

    def test_local_render_preserves_exact_samples_outside_frozen_window(self):
        ctx, plan = self.local_context("The alarm is alone here.")
        decision = single_source_region.decide(ctx, plan)
        import os

        previous = Path.cwd()
        try:
            os.chdir(self.root)
            result = single_source_region.render(ctx, decision)
        finally:
            os.chdir(previous)
        rendered, sr = sf.read(result.output_audio, dtype="float32", always_2d=True)
        self.assertEqual(sr, 1000)
        np.testing.assert_array_equal(rendered[:1000], self.wave[:1000])
        np.testing.assert_array_equal(rendered[2000:], self.wave[2000:])
        self.assertTrue(np.all(rendered[1005:1995] == 0))

    def retention_context(self):
        ctx = AudioEditContext("Keep only the keyboard and the siren", str(self.audio))
        plan = RemoveSoundPlan("samaudio", "text", "result", "keyboard and siren")
        rows = []
        for name, a, b in (("keyboard", 0.2, 0.8), ("siren", 1.5, 2.5)):
            rows.append(
                dict(
                    target_sound=name,
                    start_time=a,
                    end_time=b,
                    role="retain",
                    instruction_quote=name,
                    target_present=True,
                    target_identity_confirmed=True,
                    inventory_complete=True,
                    separable=True,
                    retained_set_complete=True,
                    only_target=True,
                    other_sounds=[],
                    evidence="An isolated observed source.",
                )
            )
        observation = dict(
            audio_evidence=dict(sha256=file_sha256(self.audio)),
            media_duration=3.0,
            source_assessments=rows,
        )
        ctx.params["removal_perception"] = dict(analysis=deepcopy(observation))
        ctx.params["edit_listening_dialogue"] = dict(
            operation="remove_sound",
            status="ready",
            original_instruction=ctx.user_prompt,
            selection=dict(scope="whole_file", occurrence="unselected"),
            turns=[dict(action="qwen", audio_source="original", analysis=observation)],
        )
        return ctx, plan

    def test_arbitrary_retained_sources_require_bound_disjoint_complete_evidence(self):
        ctx, plan = self.retention_context()
        decision = vocal_activity_retention.decide(ctx, plan)
        self.assertTrue(decision["eligible"])
        self.assertEqual(decision["source_queries"], ["keyboard", "siren"])
        for observation in (
            ctx.params["removal_perception"]["analysis"],
            ctx.params["edit_listening_dialogue"]["turns"][0]["analysis"],
        ):
            observation["source_assessments"][1]["start_time"] = 0.5
        self.assertFalse(vocal_activity_retention.decide(ctx, plan)["eligible"])

    def test_retention_masks_leakage_and_never_sums_stems(self):
        ctx, plan = self.retention_context()
        decision = vocal_activity_retention.decide(ctx, plan)
        runner = Mock(output_dir=str(self.root))
        candidate_paths = []
        for index in range(2):
            path = self.root / f"stem-{index}.wav"
            sf.write(path, np.full_like(self.wave, index + 1), 1000, subtype="FLOAT")
            candidate_paths.append(path)
        runner.run_remove.side_effect = [
            AudioEditContext(ctx.user_prompt, str(self.audio), str(p)) for p in candidate_paths
        ]
        result = vocal_activity_retention.render(ctx, plan, decision, runner)
        audio, rate = sf.read(result.output_audio, dtype="float32", always_2d=True)
        expected = np.zeros_like(self.wave)
        expected[200:800] = 1
        expected[1500:2500] = 2
        np.testing.assert_array_equal(audio, expected)
        self.assertEqual(rate, 1000)
        self.assertEqual(runner.run_remove.call_count, 2)
        self.assertFalse(vocal_activity_retention.decide(ctx, plan)["eligible"])
        vocal_activity_retention.render(ctx, plan, decision, runner)
        self.assertEqual(runner.run_remove.call_count, 2)

    @unittest.skipUnless(shutil.which("ffmpeg"), "Native-rate alignment needs ffmpeg")
    def test_native_separator_rate_is_aligned_without_changing_source_windows(self):
        ctx, plan = self.retention_context()
        decision = vocal_activity_retention.decide(ctx, plan)
        runner = Mock(output_dir=str(self.root))
        candidate = self.root / "native.wav"
        sf.write(candidate, np.full((6000, 1), 0.2, dtype=np.float32), 2000, subtype="FLOAT")
        runner.run_remove.side_effect = [
            AudioEditContext(ctx.user_prompt, str(self.audio), str(candidate)) for _ in range(2)
        ]
        result = vocal_activity_retention.render(ctx, plan, decision, runner)
        rendered, rate = sf.read(result.output_audio, dtype="float32", always_2d=True)
        self.assertEqual((rate, rendered.shape), (1000, self.wave.shape))
        self.assertTrue(np.all(rendered[:200] == 0))
        self.assertTrue(np.all(rendered[800:1500] == 0))
        self.assertTrue(np.all(rendered[2500:] == 0))
        np.testing.assert_allclose(rendered[300:700], 0.2, atol=1e-5)

    def test_more_than_two_sources_exceeds_budget_not_a_source_category_filter(self):
        ctx, plan = self.retention_context()
        ctx.user_prompt += " and the footsteps"
        ctx.params["edit_listening_dialogue"]["original_instruction"] = ctx.user_prompt
        for observed in (
            ctx.params["removal_perception"]["analysis"],
            ctx.params["edit_listening_dialogue"]["turns"][0]["analysis"],
        ):
            extra = deepcopy(observed["source_assessments"][0])
            extra.update(
                target_sound="footsteps",
                instruction_quote="footsteps",
                start_time=2.6,
                end_time=2.9,
            )
            observed["source_assessments"].append(extra)
        decision = vocal_activity_retention.decide(ctx, plan)
        self.assertFalse(decision["eligible"])
        self.assertIn("budget", decision["reason"])

    def test_missing_evidence_and_budget_do_not_fall_back_to_old_vocal_allowlist(self):
        plan = RemoveSoundPlan("samaudio", "text", "result", "speech and humming")
        ctx = AudioEditContext("Extract only speech and humming", str(self.audio))
        self.assertFalse(vocal_activity_retention.decide(ctx, plan)["eligible"])
        ctx, plan = self.retention_context()
        ctx.params["correction_budget"] = dict(retention_strategy=0)
        self.assertFalse(vocal_activity_retention.decide(ctx, plan)["eligible"])


if __name__ == "__main__":
    unittest.main()
