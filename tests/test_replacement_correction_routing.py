"""Replacement flow with unknown identity uses no extra clearing or rebinding.

The model stages are mocks; real sample comparison and runner routing are used.
"""

from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from audio_edit.analyzers.removal_focus import file_sha256
from audio_edit.models import AudioEditContext
from audio_edit.plans.add_sound_plan import AddSoundPlan
from audio_edit.plans.remove_sound_plan import RemoveSoundPlan
from audio_edit.plans.replace_sound_plan import ReplaceSoundPlan
from audio_edit.plans.temporal import ResolvedPlacement
from audio_edit.runners.replace_runner import ReplaceSoundRunner


class ReplacementCorrectionRoutingTests(unittest.TestCase):
    def test_uncertain_original_identity_preserves_residual_without_parallel_reviews(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, residual, output = (
                root / name for name in ("original.wav", "first-residual.wav", "first-mix.wav")
            )
            samples = np.linspace(-0.2, 0.2, 3000, dtype=np.float32)
            for path, waveform in (
                (original, samples),
                (residual, samples * 0.8),
                (output, samples * 0.8 + 0.01),
            ):
                sf.write(path, waveform, 1000, subtype="FLOAT")
            initial_hashes = [file_sha256(path) for path in (original, residual, output)]
            for target in ("siren", "all instruments"):
                with self.subTest(target=target):
                    instruction = f"Replace the {target} with rainfall."
                    placement = ResolvedPlacement(0, 3)
                    removal = RemoveSoundPlan(
                        "samaudio",
                        "text",
                        "residual",
                        target,
                        temporal_status="resolved",
                        placements=[placement],
                    )
                    addition = AddSoundPlan(
                        "Add rainfall",
                        False,
                        "rainfall",
                        3,
                        0,
                        3,
                        temporal_status="resolved",
                        intent={
                            "edits": [
                                {
                                    "generator": "audio",
                                    "audio_reference": None,
                                    "timeline_op": "overlay",
                                    "placement": {"kind": "cover"},
                                    "shared_window": {"start_time": 0, "end_time": 3},
                                    "replacement_material": {"mode": "independent_texture"},
                                }
                            ]
                        },
                    )
                    plan = ReplaceSoundPlan(
                        instruction,
                        target,
                        "rainfall",
                        f"Remove {target}",
                        "Add rainfall",
                        removal,
                        addition,
                        temporal_status="resolved",
                        placements=[placement],
                    )
                    ctx = AudioEditContext(instruction, str(original), selected_script="replace")
                    facts = dict(
                        audio_sha256=file_sha256(original),
                        first_observation=True,
                        origin="first_original_source_observation",
                        target_sound=target,
                        original_instruction=instruction,
                        media_duration=3.0,
                        assessment_windows=[dict(window_index=0, start_time=0, end_time=3)],
                        text=json.dumps(
                            {
                                "windows": [
                                    {
                                        "window_index": 0,
                                        "target_present": True,
                                        "target_identity_confirmed": None,
                                        "target_is_single_source": True,
                                        "inventory_complete": True,
                                        "only_target": True,
                                        "other_sounds": [],
                                        "separable": None,
                                        "evidence": "One source is audible but its identity is uncertain.",
                                    }
                                ]
                            }
                        ),
                    )
                    ctx.params["replacement_source_facts"] = deepcopy(facts)
                    runner = ReplaceSoundRunner.__new__(ReplaceSoundRunner)
                    runner.remove_runner, runner.add_runner = Mock(), Mock()

                    def remove(child, compiled):
                        self.assertIs(compiled, removal)
                        child.output_audio = str(residual)
                        child.params["separation_calls"] = [{"first_execution": True}]
                        return child

                    def add(child, compiled):
                        self.assertIs(compiled, addition)
                        self.assertEqual(child.input_audio, str(residual))
                        child.output_audio = str(output)
                        return child

                    runner.remove_runner.run_remove.side_effect = remove
                    runner.add_runner.run.side_effect = add
                    with (
                        patch("audio_edit.llm.client.LLMClient") as text_model,
                        patch(
                            "audio_edit.analyzers.qwen_audio_analyzer.QwenAudioAnalyzer"
                        ) as audio_model,
                        patch(
                            "audio_edit.analyzers.replacement_residual.render_silence"
                        ) as silence,
                        patch("audio_edit.policies.rendering.prepare_material", return_value={}),
                        patch(
                            "audio_edit.policies.rendering.material_renderer",
                            return_value=nullcontext(),
                        ),
                    ):
                        result = runner.run(ctx, plan)
                    runner.remove_runner.run_remove.assert_called_once()
                    runner.add_runner.run.assert_called_once()
                    audio_model.assert_not_called()
                    text_model.assert_not_called()
                    silence.assert_not_called()
                    self.assertEqual(result.output_audio, str(output))
                    self.assertEqual(result.params["replacement_source_facts"], facts)
                    self.assertEqual(
                        initial_hashes, [file_sha256(path) for path in (original, residual, output)]
                    )


if __name__ == "__main__":
    unittest.main()
