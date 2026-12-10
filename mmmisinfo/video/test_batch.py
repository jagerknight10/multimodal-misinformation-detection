"""Checks for disjoint cohorts and resumable, identical evidence replay."""

import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .cli import main
from .data import read_rows, split_sources, write_rows
from .evidence import freeze_evidence
from .runner import run
from .test_video import FakeClient, decision, route


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        image = self.root / 'frame.jpg'
        image.write_bytes(b'local frame for fake client')
        self.records = [{'sample_id': str(i), 'source_video_id': str(i), 'claim': f'Claim {i}',
                         'expected_verdict': 'fake' if i == 0 else 'real',
                         'frames': [{'reference': 'frame1', 'path': str(image), 'time_seconds': 0}]}
                        for i in range(2)]

    @staticmethod
    def evidence(query, *_args):
        # A failed page remains part of the fixed snapshot and is not retried by a mode.
        return ({'reference': 'fixed-search', 'tool': 'search', 'query': query,
                 'sources': [{'reference': 'fixed-search-source1', 'read_status': 'failed',
                              'snippet': 'Search result text.', 'error': 'HTTPError: 403'}]},
                {'cache_hit': True, 'pages': [{'read_status': 'failed', 'http_status': 403}]})

    def test_exact_split_keeps_mixed_size_groups_disjoint_and_reproducible(self):
        records = [dict(self.records[0], sample_id=f'{source}-{i}', source_video_id=str(source))
                   for source, size in enumerate((4, 4, 2, 2, 2, 2)) for i in range(size)]
        original = copy.deepcopy(records)
        first, remaining = split_sources(records, first_size=8, seed=42)
        self.assertEqual(len(first), 8)
        self.assertEqual(len(remaining), 8)
        self.assertFalse({r['source_video_id'] for r in first} & {r['source_video_id'] for r in remaining})
        self.assertEqual({r['sample_id'] for r in first + remaining}, {r['sample_id'] for r in records})
        self.assertEqual(split_sources(records, 8, 42), (first, remaining))
        self.assertEqual(records, original)

    def test_impossible_size_is_rejected_without_cutting_a_video(self):
        records = [dict(self.records[0], sample_id=str(i), source_video_id=str(i // 2)) for i in range(6)]
        with self.assertRaisesRegex(ValueError, 'keeping source videos together'):
            split_sources(records, 3)

    def test_split_command_preserves_existing_cohort_files(self):
        records = [dict(self.records[0], sample_id=str(i), source_video_id=str(i // 2)) for i in range(6)]
        manifest = self.root / 'all.jsonl'
        write_rows(manifest, records)
        args = ['split', '--manifest', str(manifest), '--output-dir', str(self.root / 'split'), '--first-size', '2']
        main(args)
        original = (self.root / 'split' / 'first.jsonl').read_bytes()
        main(args)
        self.assertEqual((self.root / 'split' / 'first.jsonl').read_bytes(), original)
        with self.assertRaisesRegex(ValueError, 'other examples'):
            main(args + ['--first-size', '4'])
        self.assertEqual((self.root / 'split' / 'first.jsonl').read_bytes(), original)

    def test_freeze_resumes_and_publishes_only_the_complete_manifest(self):
        output = self.root / 'frozen.jsonl'
        with patch('mmmisinfo.video.evidence.search_evidence', side_effect=self.evidence) as search:
            result = freeze_evidence(self.records, output, max_new_samples=1)
            self.assertFalse(result['complete'])
            self.assertFalse(output.exists())
            result = freeze_evidence(self.records, output, max_new_samples=1)
            self.assertTrue(result['complete'])
            self.assertEqual(search.call_count, 2)
            original = output.read_bytes()
            freeze_evidence(self.records, output)
            self.assertEqual(search.call_count, 2)
            self.assertEqual(output.read_bytes(), original)
        frozen = read_rows(output)
        self.assertEqual(len(frozen), 2)
        self.assertEqual(frozen[0]['frozen_search']['observation']['sources'][0]['read_status'], 'failed')
        self.assertEqual(result['page_errors'], 2)

    def test_video_only_download_does_not_request_released_frames(self):
        records = copy.deepcopy(self.records)
        for record in records:
            record['video_path'] = str(self.root / 'videos' / (record['source_video_id'] + '.mp4'))
            record['frames'][0]['path'] = str(self.root / 'unrequested-frame.jpg')
        manifest = self.root / 'raw.jsonl'
        write_rows(manifest, records)
        with patch('mmmisinfo.video.cli.urllib.request.urlopen', side_effect=lambda *a, **k: io.BytesIO(b'video')) as fetch, \
             patch('mmmisinfo.video.cli.inspect_video', return_value={'duration_seconds': 1}):
            main(['download-media', '--manifest', str(manifest), '--videos-only'])
        self.assertEqual(fetch.call_count, 2)
        self.assertTrue(all(call.args[0].endswith('.mp4') for call in fetch.call_args_list))
        self.assertFalse((self.root / 'unrequested-frame.jpg').exists())
        self.assertTrue(all(Path(r['video_path']).read_bytes() == b'video' for r in records))

    def test_search_failure_can_resume_without_repeating_completed_queries(self):
        output = self.root / 'frozen.jsonl'
        records = self.records + [dict(self.records[0], sample_id='2', claim='Claim 2')]
        with patch('mmmisinfo.video.evidence.search_evidence', side_effect=[
                self.evidence('Claim 0'), RuntimeError('offline'), self.evidence('Claim 2')]) as search:
            result = freeze_evidence(records, output)
        self.assertEqual(search.call_count, 3)
        self.assertEqual(result['completed'], 2)
        self.assertEqual(result['pending'], 1)
        self.assertEqual(result['errors'], 1)
        self.assertEqual(read_rows(result['error_report'])[0]['sample_id'], '1')
        self.assertFalse(output.exists())
        with patch('mmmisinfo.video.evidence.search_evidence', side_effect=self.evidence) as search:
            result = freeze_evidence(records, output)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(search.call_args.args[0], 'Claim 1')
        self.assertTrue(result['complete'])
        self.assertEqual(result['errors'], 0)
        self.assertEqual(read_rows(result['error_report']), [])
        changed = copy.deepcopy(records)
        changed[0]['claim'] = 'Changed claim'
        with self.assertRaisesRegex(ValueError, 'inputs or method changed'):
            freeze_evidence(changed, output)

    def test_legacy_collector_checkpoints_resume_but_retrieval_changes_are_rejected(self):
        output = self.root / 'frozen.jsonl'
        with patch('mmmisinfo.video.evidence.search_evidence', side_effect=self.evidence):
            result = freeze_evidence(self.records, output, max_new_samples=1)
        config_path = Path(result['checkpoint_dir']) / 'config.json'
        config = json.loads(config_path.read_text())
        config['implementation']['video/evidence.py'] = 'legacy-collector-hash'
        config_path.write_text(json.dumps(config))
        with patch('mmmisinfo.video.evidence.search_evidence', side_effect=self.evidence) as search:
            result = freeze_evidence(self.records, output)
        self.assertTrue(result['complete'])
        self.assertEqual(search.call_count, 1)
        config = json.loads(config_path.read_text())
        self.assertNotIn('video/evidence.py', config['implementation'])
        config['implementation']['retrieval/pages.py'] = 'changed-page-reader'
        config_path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, 'inputs or method changed'):
            freeze_evidence(self.records, output)

    def test_all_modes_replay_identical_frozen_observations_without_retrieval(self):
        output = self.root / 'frozen.jsonl'
        with patch('mmmisinfo.video.evidence.search_evidence', side_effect=self.evidence):
            freeze_evidence(self.records, output)
        records = read_rows(output)
        observations = []
        with patch('mmmisinfo.video.runner.search_evidence', side_effect=AssertionError('No live search')):
            for condition in ('baseline', 'unified', 'routed'):
                replies = [route(), decision(), route(), decision()] if condition == 'routed' else [decision(), decision()]
                client = FakeClient(replies)
                root = self.root / condition
                result = run(records, root, condition=condition, model=client.model, client=client,
                             with_search=True, max_tools=0, rpm=10000000)
                self.assertEqual(result['errors'], 0)
                saved = read_rows(root / f'{condition}.jsonl')
                observations.append([r['tool_observations'] for r in saved])
                self.assertTrue(all(r['evidence_source'] == 'frozen' for r in saved))
                self.assertTrue(all(r['tool_traces'][0]['frozen'] for r in saved))
                self.assertEqual(len(client.calls), 4 if condition == 'routed' else 2)
            status = run(records, self.root / 'dry', dry_run=True, with_search=True)
        self.assertEqual(observations[0], observations[1])
        self.assertEqual(observations[1], observations[2])
        self.assertEqual(status['fixed_search_queries_per_sample'], 0)
        self.assertEqual(status['evidence_source'], 'frozen')

    def test_incomplete_or_wrong_claim_snapshots_fail_before_inference(self):
        records = copy.deepcopy(self.records)
        records[0]['frozen_search'] = {'observation': self.evidence('Claim 0')[0], 'trace': {}}
        with self.assertRaisesRegex(ValueError, 'every example'):
            run(records, self.root / 'run', dry_run=True)
        records[1]['frozen_search'] = {'observation': self.evidence('Another claim')[0], 'trace': {}}
        with self.assertRaisesRegex(ValueError, 'does not match'):
            run(records, self.root / 'run', dry_run=True)


if __name__ == '__main__':
    unittest.main()
