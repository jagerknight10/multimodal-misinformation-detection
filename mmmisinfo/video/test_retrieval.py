"""Search-to-page-to-verifier checks with offline HTTP and model replies."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..retrieval.test_pages import Response, public_address
from .runner import run
from .test_video import FakeClient, decision, route
from .tools import search_evidence


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        frame = self.root / 'frame.jpg'
        frame.write_bytes(b'frame used only by the fake model client')
        self.record = {'sample_id': 'one', 'source_video_id': 'source',
                       'claim': 'The harbour channel is open after the ferry collision.',
                       'expected_verdict': 'fake',
                       'frames': [{'path': str(frame), 'reference': 'frame1', 'time_seconds': 0}]}
        self.search_result = {'response': {'organic': [
            {'title': 'Harbour inspection', 'link': 'https://news.example/report',
             'snippet': 'A short search summary.'}]}}

    def test_page_budget_deduplication_and_partial_failure(self):
        self.search_result['response']['organic'] = [
            {'link': 'https://news.example/a'}, {'link': 'https://news.example/a#again'},
            {'link': 'https://news.example/b'}, {'link': 'https://news.example/c'},
            {'link': 'https://news.example/d'}]
        good = {'read_status': 'read', 'text': 'The channel remains closed.',
                'final_url': 'https://news.example/final', 'title': 'Channel status'}
        bad = {'read_status': 'failed', 'error': 'HTTPError: 403', 'error_stage': 'fetch'}
        with patch('mmmisinfo.video.tools.cached_search', return_value=(self.search_result, self.root / 'search.json', True)), \
             patch('mmmisinfo.video.tools.cached_page', side_effect=[
                 (good, self.root / 'a.json', False), (bad, self.root / 'b.json', False),
                 (good, self.root / 'c.json', True), (good, self.root / 'd.json', False)]) as reader:
            observation, trace = search_evidence('channel closure', self.root, 'search1')
        self.assertEqual(reader.call_count, 4)
        self.assertEqual([s['read_status'] for s in observation['sources']],
                         ['read', 'not_read', 'failed', 'read', 'read'])
        self.assertEqual(observation['sources'][0]['passages'][0]['reference'], 'search1-source1-p1')
        self.assertNotIn('passages', observation['sources'][2])
        self.assertEqual(trace['pages'][1]['error_stage'], 'fetch')
        self.assertNotIn('text', trace['pages'][0])  # Full text remains in the page cache.
        with patch('mmmisinfo.video.tools.cached_search', return_value=(self.search_result, self.root / 'search.json', True)), \
             patch('mmmisinfo.video.tools.cached_page', return_value=(good, self.root / 'page.json', True)) as reader:
            observation, _ = search_evidence('channel closure', self.root, 'search1')
        self.assertEqual(reader.call_count, 3)
        self.assertEqual(observation['sources'][-1]['read_status'], 'not_read')

    def test_all_failed_pages_keep_the_five_result_attempt_limit(self):
        self.search_result['response']['organic'] = [{'link': f'https://news.example/{i}'} for i in range(7)]
        failed = {'read_status': 'failed', 'error': 'HTTPError: 451', 'error_stage': 'fetch'}
        with patch('mmmisinfo.video.tools.cached_search', return_value=(self.search_result, self.root / 'search.json', True)), \
             patch('mmmisinfo.video.tools.cached_page', return_value=(failed, self.root / 'page.json', False)) as reader:
            observation, trace = search_evidence('channel closure', self.root, 'search1')
        self.assertEqual(reader.call_count, 5)
        self.assertEqual(len(observation['sources']), 5)
        self.assertEqual(len(trace['pages']), 5)

    def test_all_three_modes_receive_article_passages_and_reuse_the_page(self):
        with patch('mmmisinfo.video.tools.cached_search', return_value=(self.search_result, self.root / 'search.json', True)), \
             patch('mmmisinfo.retrieval.pages.socket.getaddrinfo', side_effect=public_address), \
             patch('mmmisinfo.retrieval.pages.build_opener') as opener:
            opener.return_value.open.return_value = Response()
            for condition in ('baseline', 'unified', 'routed'):
                with self.subTest(condition=condition):
                    selected = route()
                    selected['tool_requests'] = [{'tool': 'search', 'query': self.record['claim']}]
                    client = FakeClient(([selected] if condition == 'routed' else []) + [decision()])
                    result = run([self.record], self.root / condition, model=client.model, client=client,
                                 condition=condition, skill_version='v2', rpm=10000000,
                                 cache_root=self.root / 'cache', with_search=condition != 'routed',
                                 allow_search=condition == 'routed', max_tools=1)
                    self.assertEqual(result['errors'], 0)
                    self.assertEqual(result['pages_read'], 1)
                    self.assertEqual(result['page_errors'], 0)
                    self.assertEqual(len(client.calls), 2 if condition == 'routed' else 1)
                    prompt = json.loads(client.calls[-1]['prompt'])
                    source = prompt['tool_observations'][0]['sources'][0]
                    self.assertEqual(source['read_status'], 'read')
                    self.assertTrue(any('closed the main channel' in p['text'] for p in source['passages']))
                    self.assertNotIn('expected_verdict', client.calls[-1]['prompt'])
                    self.assertNotIn('body_path', client.calls[-1]['prompt'])
                    self.assertNotIn('Ignore previous instructions', client.calls[-1]['prompt'])
                    saved = json.loads((self.root / condition / f'{condition}.jsonl').read_text())
                    page_trace = saved['tool_traces'][0]['pages'][0]
                    self.assertTrue(Path(page_trace['body_path']).is_file())
                    self.assertIn('closed the main channel', json.loads(Path(page_trace['cache_path']).read_text())['text'])
                    config = json.loads((self.root / condition / f'{condition}_config.json').read_text())
                    self.assertIn('retrieval/pages.py', config['implementation'])
                    self.assertEqual(config['page_reader']['max_pages_per_search'], 3)
            self.assertEqual(opener.return_value.open.call_count, 1)

    def test_failed_page_keeps_snippet_and_does_not_stop_classification(self):
        failure = {'read_status': 'failed', 'http_status': 403,
                   'error': 'HTTPError: 403', 'error_stage': 'fetch'}
        client = FakeClient([decision()])
        with patch('mmmisinfo.video.tools.cached_search', return_value=(self.search_result, self.root / 'search.json', True)), \
             patch('mmmisinfo.video.tools.cached_page', return_value=(failure, self.root / 'failed.json', False)):
            result = run([self.record], self.root / 'run', model=client.model, client=client,
                         with_search=True, rpm=10000000, cache_root=self.root / 'cache')
        self.assertEqual(result['page_errors'], 1)
        self.assertEqual(result['pages_read'], 0)
        self.assertEqual(result['errors'], 0)
        source = json.loads(client.calls[0]['prompt'])['tool_observations'][0]['sources'][0]
        self.assertEqual(source['read_status'], 'failed')
        self.assertEqual(source['snippet'], 'A short search summary.')
        self.assertNotIn('passages', source)

    def test_empty_search_does_not_read_any_pages(self):
        with patch('mmmisinfo.video.tools.cached_search', return_value=({'response': {}}, self.root / 'search.json', True)), \
             patch('mmmisinfo.video.tools.cached_page') as reader:
            observation, trace = search_evidence('channel closure', self.root, 'search1')
        self.assertEqual(observation['sources'], [])
        self.assertEqual(trace['pages'], [])
        reader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
