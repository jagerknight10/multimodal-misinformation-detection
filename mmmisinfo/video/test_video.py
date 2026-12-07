"""Offline checks for input separation, tool limits, media order, and resume."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..benchmark.soclaas import SoCLaaSClient
from .data import load_fakevv, model_input, select_sources
from .media import sample_frames
from .prompts import input_text
from .routing import parse_decision, validate_route
from .runner import run, summarize
from .tools import execute_tools


def decision():
    return {'verdict': 'fake', 'evidence_sufficiency': 'sufficient',
            'reason': 'The supplied frame conflicts with the claimed colour.', 'uncertainty': 'none',
            'findings': [{'claim': 'The square is blue', 'status': 'contradicts', 'channel': 'visual',
                          'evidence_refs': ['frame1'], 'observation': 'The square is red.'}]}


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
        return {'choices': [{'message': {'content': json.dumps(result)}}]}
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

    def test_selection_keeps_each_source_together(self):
        records = [dict(self.record, sample_id=str(i), source_video_id=str(i // 2)) for i in range(10)]
        selected = select_sources(records, max_videos=2, seed=8)
        self.assertEqual(len(selected), 4)
        for record in selected:
            self.assertEqual(sum(r['source_video_id'] == record['source_video_id'] for r in selected), 2)

    def test_route_requires_question_and_available_tools(self):
        result = route()
        result['route_reasons'] = {}
        with self.assertRaises(ValueError):
            validate_route(json.dumps(result), [], self.record)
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
                                       'start_seconds': 0, 'end_seconds': end}]
            with self.assertRaises(ValueError):
                validate_route(json.dumps(result), ['inspect_clip'], self.record)
        result['tool_requests'] = [{'tool': 'read_text', 'question': 'Read?', 'frame_index': 0}] * 4
        with self.assertRaises(ValueError):
            validate_route(json.dumps(result), ['read_text'], self.record, max_tools=3)

    def test_decision_requires_real_observation_references(self):
        result = decision()
        result['findings'][0]['evidence_refs'] = ['invented-source']
        with self.assertRaises(ValueError):
            parse_decision(json.dumps(result), {'frame1'})

    def test_a_frame_cannot_be_cited_as_observed_speech(self):
        result = decision()
        result['findings'][0]['channel'] = 'speech'
        with self.assertRaisesRegex(ValueError, 'channel'):
            parse_decision(json.dumps(result), {'frame1': {'visual', 'on_screen_text'}})
        result['findings'][0]['evidence_refs'] = []
        with self.assertRaises(ValueError):
            parse_decision(json.dumps(result), {'frame1'})

    def test_runner_executes_separate_route_and_decision_then_resumes(self):
        client = FakeClient([route(), decision()])
        options = dict(model=client.model, client=client, rpm=10000000)
        result = run([self.record], self.root / 'run', **options)
        self.assertEqual(result['accuracy'], 1)
        self.assertEqual(len(client.calls), 2)
        self.assertNotIn('expected_verdict', client.calls[0]['prompt'])
        run([self.record], self.root / 'run', **options)
        self.assertEqual(len(client.calls), 2)
        with self.assertRaisesRegex(ValueError, 'changed'):
            run([dict(self.record, claim='Another claim')], self.root / 'run', **options)
        Path(self.record['frames'][0]['path']).write_bytes(b'changed frame')
        with self.assertRaisesRegex(ValueError, 'changed'):
            run([self.record], self.root / 'run', **options)

    def test_failure_is_saved_and_not_repeated(self):
        client = FakeClient([RuntimeError('test failure')])
        options = dict(model=client.model, client=client, condition='baseline', rpm=10000000)
        result = run([self.record], self.root / 'run', **options)
        self.assertEqual(result['accuracy'], 0)
        self.assertEqual(result['errors'], 1)
        run([self.record], self.root / 'run', **options)
        self.assertEqual(len(client.calls), 1)

    def test_dry_run_does_not_construct_a_client(self):
        with patch('mmmisinfo.video.runner.SoCLaaSClient', side_effect=AssertionError('No API')):
            result = run([self.record], self.root / 'run', dry_run=True)
        self.assertEqual(result['pending'], 1)
        self.assertFalse((self.root / 'run').exists())

    def test_summary_counts_missing_examples_as_incorrect(self):
        result = summarize([self.record, dict(self.record, sample_id='two')],
                           [{'sample_id': 'one', 'decision': decision(), 'error': None}])
        self.assertEqual(result['accuracy'], 0.5)
        self.assertEqual(result['pending'], 1)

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
