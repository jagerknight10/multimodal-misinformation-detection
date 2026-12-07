"""Offline contract checks for v2 skill loading and prompt isolation."""

import os
import unittest
from unittest.mock import patch

from . import prompts
from .m4fc.prompts import instructions_for as m4fc_instructions
from ..video.prompts import instructions as video_instructions


class SkillV2Tests(unittest.TestCase):
    def test_v2_is_default_when_no_version_is_set(self):
        with patch.dict(os.environ):
            os.environ.pop('MMMISINFO_SKILL_VERSION', None)
            self.assertEqual(prompts._skill_version(), 'v2')
            self.assertIn('## U1.', video_instructions('unified'))

    def test_version_switch_changes_bundle_hash_but_not_baseline(self):
        with patch.dict(os.environ, {"MMMISINFO_SKILL_VERSION": "v1"}):
            old = prompts.prompt_manifest()
            baseline = prompts.instructions_for_condition("baseline")
        with patch.dict(os.environ, {"MMMISINFO_SKILL_VERSION": "v2"}):
            new = prompts.prompt_manifest()
            self.assertNotEqual(old["skill_bundle_hash"], new["skill_bundle_hash"])
            self.assertEqual(baseline, prompts.instructions_for_condition("baseline"))
            for name, path in new["skill_files"].items():
                self.assertIn("skills_v2", path, name)

    def test_shared_route_loads_only_passed_expert_without_audit_material(self):
        with patch.dict(os.environ, {"MMMISINFO_SKILL_VERSION": "v2"}):
            text = prompts.routed_executor_instructions(
                ["Check_textual_factuality"], {"selected_skills": ["Check_textual_factuality"]},
                "router-model")
            self.assertIn("## T3.", text)
            self.assertIn("## U5.", text)
            self.assertNotIn("## V2.", text)
            self.assertNotIn("## C2.", text)
            self.assertNotIn("6031-Support_Multimodal", text)
            self.assertNotIn("procedure_records", text)

    def test_empty_route_preserves_aggregation_without_adding_experts(self):
        with patch.dict(os.environ, {"MMMISINFO_SKILL_VERSION": "v2"}):
            text = prompts.routed_executor_instructions([], {"selected_skills": []}, "router")
            self.assertIn("## U5.", text)
            self.assertNotIn("EXPERT Check_", text)

    def test_adapters_load_v2_and_remain_within_prompt_size_budget(self):
        with patch.dict(os.environ, {"MMMISINFO_SKILL_VERSION": "v2"}):
            self.assertIn("## C3.", m4fc_instructions("routed"))
            self.assertIn("## U4.", video_instructions("unified"))
            combined = prompts.routed_skill_instructions()
            self.assertLess(len(combined.split()), 3000)
            self.assertNotIn("## T1.", prompts.router_only_instructions())

    def test_unknown_version_is_refused(self):
        with patch.dict(os.environ, {"MMMISINFO_SKILL_VERSION": "v22"}):
            with self.assertRaisesRegex(ValueError, "must be v1 or v2"):
                prompts.skill_bundle_manifest()

    def test_video_baseline_is_independent_of_the_skill_version(self):
        with patch.dict(os.environ, {'MMMISINFO_SKILL_VERSION': 'v1'}):
            original = video_instructions('baseline')
        with patch.dict(os.environ, {'MMMISINFO_SKILL_VERSION': 'v2'}):
            self.assertEqual(original, video_instructions('baseline'))
            for marker in ('## U1.', '## R1.', '## T1.', '## V1.', '## C1.'):
                self.assertNotIn(marker, original)

    def test_video_worker_loads_selected_specialists_and_aggregation_only(self):
        selected = ['Check_textual_factuality', 'Check_visual_manipulation']
        with patch.dict(os.environ, {'MMMISINFO_SKILL_VERSION': 'v2'}):
            text = video_instructions('routed', {'selected_skills': selected,
                                                'route_reasons': {name: 'Question' for name in selected}})
            self.assertIn('## T3.', text)
            self.assertIn('## V3.', text)
            self.assertIn('## U5.', text)
            self.assertIn('## U6.', text)
            self.assertNotIn('## U1.', text)
            self.assertNotIn('## U4.', text)
            self.assertNotIn('## C2.', text)
            self.assertNotIn('## R1.', text)
            self.assertNotIn('6031-Support_Multimodal', text)
            self.assertNotIn('procedure_records', text)

    def test_video_empty_route_does_not_load_any_specialist(self):
        with patch.dict(os.environ, {'MMMISINFO_SKILL_VERSION': 'v2'}):
            text = video_instructions('routed', {'selected_skills': [],
                                                'unresolved_questions': ['Missing context']})
            self.assertIn('## U5.', text)
            for marker in ('## U1.', '## T1.', '## V1.', '## C1.'):
                self.assertNotIn(marker, text)

    def test_video_routed_worker_refuses_missing_or_unknown_routes(self):
        with self.assertRaisesRegex(ValueError, 'validated route'):
            video_instructions('routed')
        with self.assertRaisesRegex(ValueError, 'Invalid specialist'):
            video_instructions('routed', {'selected_skills': ['unknown']})


if __name__ == "__main__":
    unittest.main()
