"""Offline checks for input separation, tool limits, media order, and resume."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..benchmark.soclaas import SoCLaaSClient
from .data import load_fakevv, model_input, select_sources, repair_inputs, select_samples
from .media import sample_frames
from .prompts import input_text
from .routing import parse_decision, validate_route
from .runner import run, summarize
from .tools import execute_tools


def decision():
    return {'verdict': 'fake',
            'reason': 'Frame1 shows a red square, which conflicts with the claimed blue colour.'}


def route():
    return {'visual_screen': 'no_clear_cue', 'visual_cue': 'none observed',
            'selected_skills': ['Check_cross_modal_consistency'],
            'route_reasons': {'Check_cross_modal_consistency': 'Does the frame show a blue square?'},
            'unresolved_questions': [], 'tool_requests': []}


class FakeClient:
    model = 'offline-model'
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
    def chat_media(self, prompt, frames, instructions, **kwargs):
        self.calls.append({'prompt': prompt, 'frames': frames, 'instructions': instructions})
        result = self.replies.pop(0)
        if isinstance(result, Exception):
            raise result
        return {'choices': [{'message': {'content': result if isinstance(result, str) else json.dumps(result)}}]}
    text_from_chat_response = staticmethod(SoCLaaSClient.text_from_chat_response)


class VideoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        image = self.root / 'frame.jpg'
        image.write_bytes(b'local test frame')
        self.record = {'sample_id': 'one', 'source_video_id': 'source',
                       'claim': 'The square is blue', 'expected_verdict': 'fake',
                       'frames': [{'reference': 'frame1', 'path': str(image), 'time_seconds': 0.0}],
                       'duration_seconds': 2.0, 'transcript': None, 'ocr': None, 'evidence': []}

    def test_import_keeps_only_claim_and_separates_reference_answer(self):
        data = [{'messages': [
            {'role': 'user', 'content': "<image> The news title is 'Smith's move.', is this multimodal content manipulated? Please answer yes or no."},
            {'role': 'assistant', 'content': '<answer> Yes. </answer>'}],
            'images': ['./abc/abc_frame_1.png'], 'forged_entity': 'do not send'}]
        file = self.root / 'data.json'
        file.write_text(json.dumps(data))
        records = load_fakevv(file, self.root)
        self.assertEqual(records[0]['claim'], "Smith's move.")
        self.assertEqual(records[0]['expected_verdict'], 'fake')
        prompt = input_text(records[0])
        for text in ('assistant', '<answer>', 'forged_entity', 'expected_verdict', 'Please answer'):
            self.assertNotIn(text, prompt)
        self.assertNotIn('expected_verdict', model_input(records[0]))

    def test_import_rejects_escaping_paths(self):
        data = [{'messages': [
            {'role': 'user', 'content': "The news title is 'A.', is this multimodal content manipulated?"},
            {'role': 'assistant', 'content': '<answer>No.</answer>'}],
            'images': ['../../abc/frame.png']}]
        path = self.root / 'data.json'
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            load_fakevv(path, self.root)

    def test_import_separates_inline_speech_from_title(self):
        prompt = ("The news title is 'Smith's announcement.', the news audio is "
                  "'The prime minister wasn't there.', is this multimodal content manipulated?")
        path = self.root / 'data.json'
        path.write_text(json.dumps([{'messages': [
            {'role': 'user', 'content': prompt},
            {'role': 'assistant', 'content': '<answer>No.</answer>'}],
            'images': ['./abc/frame.png']}]))
        record = load_fakevv(path, self.root)[0]
        self.assertEqual(record['claim'], "Smith's announcement.")
        self.assertEqual(record['transcript']['text'], "The prime minister wasn't there.")
        self.assertEqual(record['transcript']['segments'], [])
        self.assertNotIn('news audio', record['claim'])

    def test_selection_keeps_each_source_together(self):
        records = [dict(self.record, sample_id=str(i), source_video_id=str(i // 2)) for i in range(10)]
        selected = select_sources(records, max_videos=2, seed=8)
        self.assertEqual(len(selected), 4)
        for record in selected:
            self.assertEqual(sum(r['source_video_id'] == record['source_video_id'] for r in selected), 2)

    def test_route_rejects_unknown_specialists_and_unavailable_tools(self):
        with self.assertRaises(ValueError):
            validate_route(json.dumps({'selected_skills': ['unknown']}), [], self.record)
        result = route()
        result['tool_requests'] = [{'tool': 'search', 'question': 'Which colour?', 'query': 'colour'}]
        with self.assertRaises(ValueError):
            validate_route(json.dumps(result), [], self.record)

    def test_empty_route_is_allowed_with_unresolved_question(self):
        result = route()
        result.update(selected_skills=[], route_reasons={}, unresolved_questions=['The video cannot identify the date.'])
        self.assertEqual(validate_route(json.dumps(result), [], self.record)['selected_skills'], [])
        from ..benchmark.hybrid_routing_diagnostic import parse_router_response, _valid_route
        legacy = parse_router_response(json.dumps(result))
        self.assertTrue(_valid_route({'route': legacy}))

    def test_bad_intervals_and_excess_tools_are_rejected(self):
        for end in (3.0, float('nan'), -1):
            result = route()
            result['tool_requests'] = [{'tool': 'inspect_clip', 'question': 'Which action?',
                                       'evidence_need': 'visual_detail', 'expected_observation': 'The stated action.',
                                       'start_seconds': 0, 'end_seconds': end}]
            with self.assertRaises(ValueError):
                validate_route(json.dumps(result), ['inspect_clip'], self.record)
        result['tool_requests'] = [{'tool': 'read_text', 'question': 'Read?', 'frame_index': 0}] * 4
        with self.assertRaises(ValueError):
            validate_route(json.dumps(result), ['read_text'], self.record, max_tools=3)

    def test_minimal_and_fenced_decisions_are_accepted(self):
        self.assertEqual(parse_decision(json.dumps(decision())), decision())
        reply = dict(decision(), verdict=' FAKE ')
        self.assertEqual(parse_decision('```json\n' + json.dumps(reply) + '\n```'), decision())

    def test_native_findings_do_not_reject_or_change_a_prediction(self):
        # These two statuses caused the reported fakevv-00516/00517 failures.
        for status in ('inconclusive', 'mismatch'):
            with self.subTest(status=status):
                reply = dict(decision(), evidence_sufficiency='sufficient', findings=[
                    {'status': status, 'observation': 'The inset video is dark and indistinct.'}])
                self.assertEqual(parse_decision(json.dumps(reply)), decision())

    def test_runner_executes_separate_route_and_decision_then_resumes(self):
        reply = decision()
        reply['specialist_reports'] = {'Check_cross_modal_consistency': 'The square is red.'}
        client = FakeClient([route(), reply])
        options = dict(model=client.model, client=client, rpm=10000000, condition='routed', skill_version='v2')
        result = run([self.record], self.root / 'run', **options)
        self.assertEqual(result['accuracy'], 1)
        self.assertEqual(len(client.calls), 2)
        self.assertNotIn('expected_verdict', client.calls[0]['prompt'])
        self.assertIn('## C1.', client.calls[1]['instructions'])
        self.assertIn('## U5.', client.calls[1]['instructions'])
        self.assertNotIn('## U1.', client.calls[1]['instructions'])
        self.assertNotIn('## T1.', client.calls[1]['instructions'])
        saved = json.loads((self.root / 'run' / 'routed.jsonl').read_text())
        self.assertEqual(saved['decision'], decision())
        self.assertEqual(json.loads(saved['raw_response'])['specialist_reports'], reply['specialist_reports'])
        self.assertEqual(saved['api_responses']['verifier'],
                         {'choices': [{'message': {'content': saved['raw_response']}}]})
        self.assertEqual(saved['verifier_instructions'], client.calls[1]['instructions'])
        run([self.record], self.root / 'run', **options)
        self.assertEqual(len(client.calls), 2)
        with self.assertRaisesRegex(ValueError, 'changed'):
            run([dict(self.record, claim='Another claim')], self.root / 'run', **options)
        Path(self.record['frames'][0]['path']).write_bytes(b'changed frame')
        with self.assertRaisesRegex(ValueError, 'changed'):
            run([self.record], self.root / 'run', **options)

    def test_explicit_version_is_pinned_and_restores_the_environment(self):
        client = FakeClient([decision()])
        with patch.dict(os.environ, {'MMMISINFO_SKILL_VERSION': 'v1'}):
            run([self.record], self.root / 'run', model=client.model, client=client,
                skill_version='v2', rpm=10000000)
            self.assertEqual(os.environ['MMMISINFO_SKILL_VERSION'], 'v1')
        config = json.loads((self.root / 'run' / 'unified_config.json').read_text())
        self.assertEqual(config['skill_version'], 'v2')
        self.assertTrue(all('skills_v2' in p for p in config['skill_files'].values()))
        self.assertIn('## U4.', client.calls[0]['instructions'])
        self.assertIn('textual', config['skills'])
        self.assertIn('visual', config['skills'])
        self.assertIn('cross_modal', config['skills'])

    def test_changing_a_specialist_invalidates_resume(self):
        from ..benchmark.prompts import _read_skill
        client = FakeClient([decision()])
        options = dict(model=client.model, client=client, skill_version='v2', rpm=10000000)
        run([self.record], self.root / 'run', **options)
        def changed(name):
            return _read_skill(name) + ('\nChanged visual routine.' if name == 'visual' else '')
        with patch('mmmisinfo.video.runner._read_skill', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'changed'):
                run([self.record], self.root / 'run', **options)

    def test_routed_worker_accepts_zero_to_three_specialists(self):
        from .prompts import CHECKS
        for count in range(4):
            with self.subTest(count=count):
                selected = list(CHECKS[:count])
                client = FakeClient([{'selected_skills': selected}, decision()])
                result = run([self.record], self.root / f'route-{count}', model=client.model,
                             client=client, condition='routed', skill_version='v2',
                             max_tools=0, rpm=10000000)
                self.assertEqual(result['errors'], 0)
                self.assertEqual(result['accuracy'], 1)
                self.assertEqual(len(client.calls), 2)
                for name, marker in zip(CHECKS, ('## T1.', '## V1.', '## C1.')):
                    self.assertEqual(marker in client.calls[1]['instructions'], name in selected)

    def test_three_conditions_use_the_same_final_output_contract(self):
        from .prompts import DECISION
        for condition in ('baseline', 'unified', 'routed'):
            with self.subTest(condition=condition):
                client = FakeClient(([route()] if condition == 'routed' else []) + [decision()])
                result = run([self.record], self.root / condition, model=client.model,
                             client=client, condition=condition, skill_version='v2',
                             max_tools=0, rpm=10000000)
                self.assertEqual(result['errors'], 0)
                self.assertEqual(len(client.calls), 2 if condition == 'routed' else 1)
                self.assertIn(DECISION, client.calls[-1]['instructions'])
                saved = json.loads((self.root / condition / f'{condition}.jsonl').read_text())
                self.assertEqual(saved['decision'], decision())

    def test_failure_is_saved_then_retried_once_on_restart(self):
        client = FakeClient([RuntimeError('test failure'), decision()])
        options = dict(model=client.model, client=client, condition='baseline', rpm=10000000)
        result = run([self.record], self.root / 'run', **options)
        self.assertEqual(result['accuracy'], 0)
        self.assertEqual(result['errors'], 1)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result['completed'], 0)
        self.assertEqual(result['pending'], 1)
        self.assertFalse(result['complete'])
        result = run([self.record], self.root / 'run', **options)
        self.assertEqual(result['errors'], 0)
        self.assertEqual(result['completed'], 1)
        self.assertTrue(result['complete'])
        self.assertEqual(result['accuracy'], 1)
        self.assertEqual(result['attempts'], 2)
        history = [json.loads(line) for line in (self.root / 'run' / 'baseline.jsonl').read_text().splitlines()]
        self.assertEqual([r['attempt'] for r in history], [1, 2])
        self.assertEqual(history[0]['error'], 'RuntimeError: test failure')
        run([self.record], self.root / 'run', **options)
        self.assertEqual(len(client.calls), 2)

    def test_failed_sample_does_not_block_later_samples_and_success_is_not_repeated(self):
        records = [self.record, dict(self.record, sample_id='two')]
        client = FakeClient([RuntimeError('offline'), decision(), decision()])
        options = dict(model=client.model, client=client, condition='baseline', rpm=10000000)
        result = run(records, self.root / 'run', **options)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(result['completed'], 1)
        self.assertEqual(result['attempted'], 2)
        self.assertEqual(result['pending'], 1)
        self.assertEqual(result['accuracy'], 0.5)
        result = run(records, self.root / 'run', **options)
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(result['completed'], 2)
        self.assertEqual(result['accuracy'], 1)
        history = [json.loads(line) for line in (self.root / 'run' / 'baseline.jsonl').read_text().splitlines()]
        self.assertEqual([r['sample_id'] for r in history], ['one', 'two', 'one'])

    def test_invalid_response_is_retried_but_valid_wrong_prediction_is_not(self):
        client = FakeClient([{'verdict': 'unknown', 'reason': 'Invalid answer'},
                             {'verdict': 'real', 'reason': 'A valid but incorrect prediction.'}])
        options = dict(model=client.model, client=client, condition='unified', rpm=10000000)
        first = run([self.record], self.root / 'run', **options)
        self.assertEqual(first['errors'], 1)
        second = run([self.record], self.root / 'run', **options)
        self.assertTrue(second['complete'])
        self.assertEqual(second['errors'], 0)
        self.assertEqual(second['accuracy'], 0)
        run([self.record], self.root / 'run', **options)
        self.assertEqual(len(client.calls), 2)

    def test_dry_run_does_not_construct_a_client(self):
        with patch('mmmisinfo.video.runner.SoCLaaSClient', side_effect=AssertionError('No API')):
            result = run([self.record], self.root / 'run', dry_run=True)
        self.assertEqual(result['pending'], 1)
        self.assertFalse((self.root / 'run').exists())

    def test_summary_excludes_pending_examples_from_progress_accuracy(self):
        result = summarize([self.record, dict(self.record, sample_id='two')],
                           [{'sample_id': 'one', 'decision': decision(), 'error': None}])
        self.assertEqual(result['accuracy'], 1.0)
        self.assertEqual(result['full_manifest_accuracy'], 0.5)
        self.assertEqual(result['pending'], 1)

    def test_two_of_ten_progress_does_not_report_ten_percent_accuracy(self):
        records = [dict(self.record, sample_id=str(i), expected_verdict='real' if i % 2 else 'fake')
                   for i in range(10)]
        result = summarize(records, [{'sample_id': str(i), 'decision': decision(), 'error': None}
                                     for i in range(2)])
        self.assertEqual(result['accuracy'], 0.5)
        self.assertEqual(result['full_manifest_accuracy'], 0.1)
        self.assertEqual(result['pending'], 8)
        self.assertFalse(result['complete'])

    def test_no_completed_examples_has_no_progress_accuracy(self):
        result = summarize([self.record], [])
        self.assertIsNone(result['accuracy'])
        self.assertIsNone(result['macro_f1'])

    def test_missing_or_ambiguous_final_decision_is_not_guessed(self):
        for reply in ({'reason': 'Could be fake.'}, dict(decision(), verdict='real or fake'),
                      dict(decision(), verdict=None), dict(decision(), reason=''),
                      dict(decision(), reason=['report']), ['fake'], 'This seems fake.'):
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                parse_decision(json.dumps(reply))

    def test_report_format_is_not_checked(self):
        for report in ('A compact report.', {'textual': 'Not established.'}, [], None):
            self.assertEqual(parse_decision(json.dumps(dict(decision(), specialist_reports=report))), decision())

    def test_route_notes_are_optional_and_do_not_control_dispatch(self):
        result = validate_route(json.dumps({'selected_skills': [], 'visual_screen': 'limited visibility',
                                            'verdict': 'fake'}), [], self.record)
        self.assertEqual(result['tool_requests'], [])
        self.assertNotIn('verdict', result)

    def test_valid_visual_request_is_accepted(self):
        result = route()
        result['tool_requests'] = [{'tool': 'inspect_clip', 'question': 'Which colour appears?',
                                   'start_seconds': 0, 'end_seconds': 1}]
        self.assertEqual(len(validate_route(json.dumps(result), ['inspect_clip'], self.record)['tool_requests']), 1)

    def test_tool_arguments_are_checked_without_report_metadata(self):
        for request in ({'tool': 'read_text', 'frame_index': -1},
                        {'tool': 'read_text', 'frame_index': 1},
                        {'tool': 'read_text', 'frame_index': True},
                        {'tool': 'search'}, {'tool': 'search', 'query': ' '}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                validate_route(json.dumps({'selected_skills': [], 'tool_requests': [request]}),
                               ['read_text', 'search'], self.record)
        minimal = {'selected_skills': [], 'tool_requests': [{'tool': 'search', 'query': 'colour'}]}
        selected = validate_route(json.dumps(minimal), ['search'], self.record)
        observation = {'reference': 'tool1', 'tool': 'search', 'sources': []}
        with patch('mmmisinfo.video.tools.search_evidence', return_value=(observation, {})) as search:
            observations, frames, _ = execute_tools(selected, self.record, None, self.root, 'asr')
        self.assertEqual(search.call_args.args[0], 'colour')
        self.assertNotIn('error', observations[0])
        self.assertEqual(frames, [])

    def test_unified_default_makes_one_call_and_fixed_retrieval_does_not_need_router(self):
        client = FakeClient([decision()])
        observation = {'reference': 'fixed-search', 'tool': 'search', 'sources': [
            {'reference': 'fixed-search-source1', 'snippet': 'Independent source.'}]}
        with patch('mmmisinfo.video.runner.search_evidence', return_value=(observation, {'cache_hit': True})) as search:
            result = run([self.record], self.root / 'run', model=client.model, client=client,
                         rpm=10000000, with_search=True)
        self.assertEqual(search.call_args.args[0], self.record['claim'])
        self.assertEqual(len(client.calls), 1)
        self.assertIn('Independent source.', client.calls[0]['prompt'])
        self.assertEqual(result['accuracy'], 1.0)

    def test_old_malformed_prepared_claim_is_rejected_before_model_access(self):
        broken = dict(self.record, claim="A headline.', the news audio is 'speech")
        with patch('mmmisinfo.video.runner.SoCLaaSClient', side_effect=AssertionError('No API')):
            with self.assertRaisesRegex(ValueError, 'repair-inputs'):
                run([broken], self.root / 'run')

    def test_input_repair_keeps_prepared_frames_asr_and_ocr(self):
        data = [{'messages': [
            {'role': 'user', 'content': "The news title is 'Correct title.', the news audio is 'Old speech.', is this multimodal content manipulated?"},
            {'role': 'assistant', 'content': '<answer>Yes.</answer>'}], 'images': ['./source/frame.png']}]
        path = self.root / 'annotations.json'
        path.write_text(json.dumps(data))
        prepared = dict(self.record, sample_id='fakevv-00000', claim='Broken title plus audio',
                        transcript={'reference': 'audio1', 'text': 'Our new ASR text'},
                        ocr={'reference': 'ocr1', 'text': 'Our OCR text'})
        repaired = repair_inputs([prepared], path)[0]
        self.assertEqual(repaired['claim'], 'Correct title.')
        for key in ('sample_id', 'source_video_id', 'expected_verdict', 'frames', 'transcript', 'ocr'):
            self.assertEqual(repaired[key], prepared[key])
        self.assertEqual(prepared['claim'], 'Broken title plus audio')
        prepared['source_video_id'] = 'another_source'
        with self.assertRaises(ValueError):
            repair_inputs([prepared], path)

    def test_exact_sample_selection_is_explicit_and_rejects_missing_ids(self):
        records = [self.record, dict(self.record, sample_id='two')]
        self.assertEqual([r['sample_id'] for r in select_samples(records, ['two', 'one'])], ['two', 'one'])
        with self.assertRaises(ValueError):
            select_samples(records, ['absent'])

    def test_repair_command_preserves_old_file_and_does_not_call_models(self):
        from .cli import main
        annotations = self.root / 'annotations.json'
        annotations.write_text(json.dumps([{'messages': [
            {'role': 'user', 'content': "The news title is 'Correct.', is this multimodal content manipulated?"},
            {'role': 'assistant', 'content': '<answer>Yes.</answer>'}], 'images': ['./source/frame.png']}]))
        record = dict(self.record, sample_id='fakevv-00000', claim='Incorrect parsing')
        manifest = self.root / 'prepared.jsonl'
        manifest.write_text(json.dumps(record) + '\n')
        original = manifest.read_bytes()
        output = self.root / 'fixed.jsonl'
        with patch('mmmisinfo.video.cli.SoCLaaSClient', side_effect=AssertionError('No API')):
            main(['repair-inputs', '--manifest', str(manifest), '--annotations', str(annotations),
                  '--output', str(output)])
            with self.assertRaisesRegex(ValueError, 'new output path'):
                main(['repair-inputs', '--manifest', str(manifest), '--annotations', str(annotations),
                      '--output', str(manifest)])
        self.assertEqual(manifest.read_bytes(), original)
        self.assertEqual(json.loads(output.read_text())['claim'], 'Correct.')

    def test_tool_failure_is_reported_without_creating_a_source(self):
        selected = route()
        selected['tool_requests'] = [{'tool': 'search', 'question': 'Which event?', 'query': 'event'}]
        with patch('mmmisinfo.video.tools.cached_search', side_effect=RuntimeError('offline')):
            observations, frames, _ = execute_tools(selected, self.record, None, self.root, 'asr')
        self.assertIn('error', observations[0])
        self.assertNotIn('sources', observations[0])
        self.assertEqual(frames, [])

    def test_multi_image_client_sends_order_and_times(self):
        client = SoCLaaSClient.__new__(SoCLaaSClient)
        client.model = 'offline-model'
        sent = []
        client._post = lambda path, payload: sent.append(payload) or {}
        frames = self.record['frames'] + [dict(self.record['frames'][0], reference='frame2', time_seconds=1.0)]
        client.chat_media('claim', frames, 'instructions')
        parts = sent[0]['messages'][1]['content']
        self.assertEqual([p['type'] for p in parts], ['text', 'text', 'image_url', 'text', 'image_url'])
        self.assertIn('0.000 seconds', parts[1]['text'])
        self.assertIn('frame2', parts[3]['text'])

    def test_real_video_sampling_retains_temporal_order(self):
        import cv2
        import numpy as np
        path = self.root / 'test.avi'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 64))
        self.assertTrue(writer.isOpened())
        for value in range(10):
            writer.write(np.full((64, 64, 3), value * 20, dtype=np.uint8))
        writer.release()
        frames, info = sample_frames(path, self.root / 'cache', count=4)
        self.assertAlmostEqual(info['duration_seconds'], 2.0)
        self.assertEqual([f['time_seconds'] for f in frames], sorted(f['time_seconds'] for f in frames))
        intensities = [cv2.imread(f['path']).mean() for f in frames]
        self.assertEqual(intensities, sorted(intensities))
        again, _ = sample_frames(path, self.root / 'cache', count=4)
        self.assertEqual(frames, again)

    def test_contact_sheets_keep_all_frames_within_gateway_limit(self):
        from PIL import Image
        image = self.root / 'valid.png'
        Image.new('RGB', (80, 60), 'red').save(image)
        client = SoCLaaSClient.__new__(SoCLaaSClient)
        client.model = 'offline-model'
        sent = []
        client._post = lambda path, payload: sent.append(payload) or {}
        frames = [{'path': str(image), 'reference': f'frame{i}', 'time_seconds': float(i)}
                  for i in range(12)]
        client.chat_media('claim', frames, 'instructions')
        parts = sent[0]['messages'][1]['content']
        self.assertEqual(sum(p['type'] == 'image_url' for p in parts), 4)
        descriptions = '\n'.join(p.get('text', '') for p in parts)
        for i in range(12):
            self.assertIn(f'Frame frame{i} at {i:.3f} seconds', descriptions)


if __name__ == '__main__':
    unittest.main()
