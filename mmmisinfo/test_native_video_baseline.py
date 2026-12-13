"""Check native-video baseline inputs, retries, and persisted decisions offline."""

import base64
import copy
import json
import tempfile
import unittest
from pathlib import Path

from .benchmark.soclaas import SoCLaaSClient
from .native_video_baseline import QUESTION, run


class FakeClient:
    model = 'offline-model'

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def _post(self, path, payload):
        self.requests.append((path, payload))
        result = self.replies.pop(0)
        if isinstance(result, Exception):
            raise result
        return {'choices': [{'message': {'content': json.dumps(result)}}]}

    text_from_chat_response = staticmethod(SoCLaaSClient.text_from_chat_response)


class NativeVideoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / 'video.mp4'
        self.video.write_bytes(b'video input bytes')
        self.record = {'sample_id': 'one', 'source_video_id': 'v1', 'expected_verdict': 'real',
                       'claim': 'A caption.', 'video_path': str(self.video),
                       'transcript': {'text': 'Words spoken.', 'api_response': 'SECRET_TRACE'},
                       'ocr': {'text': 'SECRET_OCR'}, 'frames': [{'path': 'SECRET_FRAME'}],
                       'evidence': [{'text': 'SECRET_EVIDENCE'}],
                       'frozen_search': {'observation': {'snippet': 'SECRET_SEARCH'}}}

    def test_only_native_video_caption_and_transcript_reach_model(self):
        reply = {'verdict': 'real', 'reason': 'The visible scene supports the caption.'}
        client = FakeClient([reply])
        result = run([self.record], self.root / 'run', model=client.model, client=client, rpm=10000000)
        self.assertTrue(result['complete'])
        self.assertEqual(result['accuracy'], 1)
        endpoint, payload = client.requests[0]
        self.assertEqual(endpoint, 'chat/completions')
        self.assertEqual(len(payload['messages']), 1)
        content = payload['messages'][0]['content']
        self.assertEqual([item['type'] for item in content], ['text', 'video_url'])
        self.assertEqual(content[0]['text'], QUESTION.format(caption='A caption.', transcript='Words spoken.'))
        self.assertEqual(base64.b64decode(content[1]['video_url']['url'].split(',', 1)[1]), b'video input bytes')
        for excluded in ('SECRET_OCR', 'SECRET_FRAME', 'SECRET_EVIDENCE', 'SECRET_SEARCH',
                         'SECRET_TRACE', 'expected_verdict', 'SKILL'):
            self.assertNotIn(excluded, json.dumps(payload))
        saved = json.loads((self.root / 'run' / 'native_baseline.jsonl').read_text())
        self.assertEqual(saved['decision'], reply)
        self.assertEqual(json.loads(saved['raw_response']), reply)
        self.assertNotIn('data:video', json.dumps(saved))
        self.assertIn('Respond with real or fake along with reasoning.', saved['verifier_prompt'])

    def test_failed_response_retries_and_success_is_not_repeated(self):
        other = dict(self.record, sample_id='two', claim='Another caption.')
        client = FakeClient([RuntimeError('offline'), {'verdict': 'fake', 'reason': 'A reason.'},
                             {'verdict': 'real', 'reason': 'Another reason.'}])
        opts = dict(model=client.model, client=client, rpm=10000000)
        first = run([self.record, other], self.root / 'run', **opts)
        self.assertEqual((first['completed'], first['errors']), (1, 1))
        second = run([self.record, other], self.root / 'run', **opts)
        self.assertEqual((second['completed'], second['errors']), (2, 0))
        self.assertEqual(len(client.requests), 3)
        run([self.record, other], self.root / 'run', **opts)
        self.assertEqual(len(client.requests), 3)
        rows = [json.loads(line) for line in (self.root / 'run' / 'native_baseline.jsonl').read_text().splitlines()]
        self.assertEqual([r['sample_id'] for r in rows], ['one', 'two', 'one'])
        self.assertEqual([r['attempt'] for r in rows], [1, 1, 2])
        self.assertEqual(second['accuracy'], 0.5)

    def test_missing_transcript_and_video_are_reported(self):
        no_transcript = dict(self.record, transcript=None)
        no_video = dict(self.record, sample_id='two', video_path=str(self.root / 'missing.mp4'))
        client = FakeClient([])
        result = run([no_transcript, no_video], self.root / 'run', model=client.model, client=client, rpm=10000000)
        self.assertEqual(result['errors'], 2)
        self.assertEqual(result['pending'], 2)
        self.assertEqual(len(client.requests), 0)
        rows = [json.loads(line) for line in (self.root / 'run' / 'native_baseline.jsonl').read_text().splitlines()]
        self.assertIn('Missing audio transcript', rows[0]['error'])
        self.assertIn('Video not found', rows[1]['error'])

    def test_method_and_inputs_are_checked_before_resume(self):
        client = FakeClient([{'verdict': 'real', 'reason': 'A reason.'}])
        opts = dict(model=client.model, client=client, rpm=10000000)
        run([self.record], self.root / 'run', **opts)
        modified = copy.deepcopy(self.record)
        modified['transcript']['text'] = 'Different transcript.'
        with self.assertRaisesRegex(ValueError, 'changed'):
            run([modified], self.root / 'run', **opts)
        self.video.write_bytes(b'changed video')
        with self.assertRaisesRegex(ValueError, 'changed'):
            run([self.record], self.root / 'run', **opts)

    def test_dry_run_reports_missing_inputs_without_writing(self):
        row = dict(self.record, transcript=None, video_path=str(self.root / 'absent.mp4'))
        result = run([row], self.root / 'dry', dry_run=True)
        self.assertEqual(result['missing_transcripts'], 1)
        self.assertEqual(result['missing_video_files'], 1)
        self.assertFalse((self.root / 'dry').exists())


if __name__ == '__main__':
    unittest.main()
