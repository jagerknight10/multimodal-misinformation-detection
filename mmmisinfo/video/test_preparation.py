"""Preparation continues after media failures without dropping cohort examples."""

import copy
import errno
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .cli import main
from .data import read_rows, write_rows
from .media import inspect_video
from .preparation import prepare_records


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        image = self.root / 'frame.jpg'
        image.write_bytes(b'frame')
        self.frames = [{'reference': 'frame1', 'path': str(image), 'time_seconds': 0.5}]
        self.records = []
        for name in ('bad', 'good'):
            video = self.root / f'{name}.mp4'
            video.write_bytes(name.encode())
            self.records.append({'sample_id': name, 'source_video_id': name, 'claim': name,
                                 'expected_verdict': 'real', 'video_path': str(video),
                                 'frames': copy.deepcopy(self.frames)})
        self.output = self.root / 'prepared.jsonl'

    def good_sample(self, *_args):
        return copy.deepcopy(self.frames), {'duration_seconds': 1.0, 'fps': 25.0}

    def test_failure_checkpoint_repair_and_no_repeated_asr_or_ocr(self):
        def sample(path, *_args, **_kwargs):
            if Path(path).read_bytes() == b'bad':
                raise ValueError('Cannot read video')
            return self.good_sample()
        with patch('mmmisinfo.video.preparation.sample_frames', side_effect=sample), \
             patch('mmmisinfo.video.preparation.transcribe_video', return_value={'reference': 'audio1', 'text': 'Speech'}) as asr, \
             patch('mmmisinfo.video.preparation.read_text', return_value={'reference': 'ocr1', 'text': 'Visible text'}) as ocr:
            options = dict(sample_video=True, transcribe=True, ocr=True, client=object())
            result = prepare_records(self.records, self.output, **options)
            self.assertFalse(result['complete'])
            self.assertEqual(result['completed'], 1)
            self.assertEqual(result['pending'], 1)
            self.assertFalse(self.output.exists())
            failures = read_rows(result['error_report'])
            self.assertEqual(failures[0]['sample_id'], 'bad')
            self.assertEqual(failures[0]['stage'], 'sample_video')
            self.assertEqual(asr.call_count, 1)
            self.assertEqual(ocr.call_count, 1)
            Path(self.records[0]['video_path']).write_bytes(b'repaired')
            result = prepare_records(self.records, self.output, **options)
            self.assertTrue(result['complete'])
            self.assertEqual(result['completed'], 2)
            self.assertEqual(result['errors'], 0)
            self.assertEqual(asr.call_count, 2)
            self.assertEqual(ocr.call_count, 2)
            self.assertEqual(read_rows(result['error_report']), [])
            prepare_records(self.records, self.output, **options)
            self.assertEqual(asr.call_count, 2)
            self.assertEqual(ocr.call_count, 2)
        self.assertEqual([r['sample_id'] for r in read_rows(self.output)], ['bad', 'good'])

    def test_changed_settings_do_not_mix_preparation_checkpoints(self):
        with patch('mmmisinfo.video.preparation.sample_frames', side_effect=self.good_sample):
            prepare_records(self.records, self.output, sample_video=True)
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                prepare_records(self.records, self.output, sample_video=True, frames=4)

    def test_missing_and_empty_videos_have_distinct_errors(self):
        with self.assertRaisesRegex(FileNotFoundError, 'missing'):
            inspect_video(self.root / 'missing.mp4')
        path = self.root / 'empty.mp4'
        path.touch()
        with self.assertRaisesRegex(ValueError, 'empty'):
            inspect_video(path)

    def test_disk_full_stops_before_more_work(self):
        with patch('mmmisinfo.video.preparation.sample_frames', side_effect=OSError(errno.ENOSPC, 'Disk full')) as sample:
            with self.assertRaises(OSError):
                prepare_records(self.records, self.output, sample_video=True)
        self.assertEqual(sample.call_count, 1)

    def test_targeted_download_repairs_only_the_bad_video(self):
        manifest = self.root / 'input.jsonl'
        write_rows(manifest, self.records)
        def inspect(path):
            if Path(path).read_bytes() == b'bad':
                raise ValueError('Cannot read video')
            return {'duration_seconds': 1}
        with patch('mmmisinfo.video.cli.inspect_video', side_effect=inspect), \
             patch('mmmisinfo.video.cli.urllib.request.urlopen', return_value=io.BytesIO(b'repaired')) as fetch:
            main(['download-media', '--manifest', str(manifest), '--videos-only',
                  '--repair', '--sample-id', 'bad'])
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(Path(self.records[0]['video_path']).read_bytes(), b'repaired')
        self.assertEqual(Path(self.records[1]['video_path']).read_bytes(), b'good')

    def test_incomplete_download_does_not_replace_existing_video(self):
        manifest = self.root / 'input.jsonl'
        write_rows(manifest, self.records)
        response = io.BytesIO(b'short')
        response.headers = {'Content-Length': '1000'}
        with patch('mmmisinfo.video.cli.inspect_video', side_effect=ValueError('Cannot read video')), \
             patch('mmmisinfo.video.cli.urllib.request.urlopen', return_value=response):
            with self.assertRaisesRegex(OSError, 'Incomplete download'):
                main(['download-media', '--manifest', str(manifest), '--videos-only',
                      '--repair', '--sample-id', 'bad'])
        self.assertEqual(Path(self.records[0]['video_path']).read_bytes(), b'bad')


if __name__ == '__main__':
    unittest.main()
