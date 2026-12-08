"""Commands for dataset audit, media preparation, and video evaluation."""

import argparse
import copy
import json
import ssl
import urllib.request
from datetime import datetime
from pathlib import Path

import certifi

from ..benchmark.soclaas import SoCLaaSClient
from ..benchmark.runner import RateLimiter
from .client import PacedClient
from .data import (audit, digest, load_fakevv, read_rows, select_sources, split_sources,
                   write_json, write_rows, repair_inputs, select_samples)
from .evidence import freeze_evidence
from .media import inspect_video, sample_frames, transcribe_video
from .runner import run
from .tools import read_text


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest='command', required=True)
    commands.add_parser('models', help='Read SoCLaaS model capabilities; no inference')
    fetch = commands.add_parser('fetch-metadata', help='Download the public FakeVV test annotations only')
    fetch.add_argument('--output-dir', type=Path, default=Path('data/video/FakeVV/raw'))
    convert = commands.add_parser('import-fakevv', help='Separate model inputs from reference decisions')
    convert.add_argument('--annotations', type=Path, required=True)
    convert.add_argument('--frame-root', type=Path, required=True)
    convert.add_argument('--video-root', type=Path)
    convert.add_argument('--output', type=Path, required=True)
    convert.add_argument('--max-videos', type=int)
    convert.add_argument('--seed', type=int, default=20261125)
    split = commands.add_parser('split', help='Keep source videos together in a fixed first and remaining cohort')
    split.add_argument('--manifest', type=Path, required=True)
    split.add_argument('--output-dir', type=Path, required=True)
    split.add_argument('--first-size', type=int, default=1000)
    split.add_argument('--seed', type=int, default=42)
    repair = commands.add_parser('repair-inputs', help='Repair title parsing without repeating media processing')
    repair.add_argument('--manifest', type=Path, required=True)
    repair.add_argument('--annotations', type=Path, required=True)
    repair.add_argument('--output', type=Path, required=True)
    download = commands.add_parser('download-media', help='Download only the FakeVV media named in a manifest')
    download.add_argument('--manifest', type=Path, required=True)
    download.add_argument('--videos', action='store_true', help='Also download the raw video files')
    download.add_argument('--videos-only', action='store_true',
                          help='Download only raw videos for prepare --sample-video')
    download.add_argument('--max-new-files', type=int, default=20)
    prepare = commands.add_parser('prepare', help='Prepare local media and optional ASR/text observations')
    prepare.add_argument('--manifest', type=Path, required=True)
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument('--cache-dir', type=Path, default=Path('data/video/cache'))
    prepare.add_argument('--sample-video', action='store_true', help='Sample raw video instead of using released frames')
    prepare.add_argument('--frames', type=int, default=8)
    prepare.add_argument('--transcribe', action='store_true', help='Make cached ASR calls; requires ffmpeg')
    prepare.add_argument('--read-text', action='store_true', help='Make cached vision calls to read text')
    prepare.add_argument('--model', default='qwen3-vl:32b')
    prepare.add_argument('--asr-model', default='whisper-large-v3')
    prepare.add_argument('--rpm', type=float, default=2)
    freeze = commands.add_parser('freeze-evidence', help='Collect search and page passages once for all conditions')
    freeze.add_argument('--manifest', type=Path, required=True)
    freeze.add_argument('--output', type=Path, required=True)
    freeze.add_argument('--cache-dir', type=Path, default=Path('data/video/cache'))
    freeze.add_argument('--max-new-samples', type=int)
    evaluate = commands.add_parser('run', help='Run or resume a condition with terminal saved errors')
    evaluate.add_argument('--manifest', type=Path, required=True)
    evaluate.add_argument('--output-dir', type=Path,
                          help='Results folder; defaults to results/video/<current-time>')
    evaluate.add_argument('--condition', choices=['baseline', 'unified', 'routed'], default='unified')
    evaluate.add_argument('--skill-version', choices=['v1', 'v2'],
                          help='Skill bundle; defaults to MMMISINFO_SKILL_VERSION or v2')
    evaluate.add_argument('--sample-id', action='append', help='Run these exact IDs; repeat for several samples')
    evaluate.add_argument('--with-search', action='store_true',
                          help='Search the claim and read result pages before any condition')
    evaluate.add_argument('--model', default='qwen3-vl:32b')
    evaluate.add_argument('--router-model')
    evaluate.add_argument('--cache-dir', type=Path, default=Path('data/video/cache'))
    evaluate.add_argument('--allow-search', action='store_true')
    evaluate.add_argument('--allow-asr', action='store_true')
    evaluate.add_argument('--allow-ocr', action='store_true')
    evaluate.add_argument('--asr-model', default='whisper-large-v3')
    evaluate.add_argument('--max-tools', type=int, default=3)
    evaluate.add_argument('--max-output-tokens', type=int, default=1800)
    evaluate.add_argument('--rpm', type=float, default=2)
    evaluate.add_argument('--max-new-samples', type=int)
    evaluate.add_argument('--dry-run', action='store_true')
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == 'models':
        reply = SoCLaaSClient(max_retries=0, timeout=30).models()
        for item in reply.get('data', []):
            spec = item.get('soclaas', {})
            print(json.dumps({'id': item['id'], 'name': spec.get('display_name'),
                              'modalities': spec.get('input_modalities'),
                              'capabilities': spec.get('capabilities')}, ensure_ascii=False))
    elif args.command == 'fetch-metadata':
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / 'fakevv_test_data.json'
        url = 'https://raw.githubusercontent.com/zfr00/Fact-R1/main/data_config/fakevv_test_data.json'
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, timeout=60, context=context) as response:
            data = response.read()
        json.loads(data)
        if output.is_file() and output.read_bytes() != data:
            raise ValueError('Remote annotations changed; choose a new output directory')
        output.write_bytes(data)
        print(output)
    elif args.command == 'import-fakevv':
        records = select_sources(load_fakevv(args.annotations, args.frame_root, args.video_root),
                                 args.max_videos, args.seed)
        write_rows(args.output, records)
        report = audit(records)
        args.output.with_suffix('.audit.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    elif args.command == 'repair-inputs':
        if args.output.resolve() == args.manifest.resolve():
            raise ValueError('Use a new output path to preserve the original prepared inputs')
        records = repair_inputs(read_rows(args.manifest), args.annotations)
        if args.output.exists() and read_rows(args.output) != records:
            raise ValueError('Output already contains other inputs; choose a new output path')
        write_rows(args.output, records)
        print(json.dumps({'examples': len(records), 'output': str(args.output),
                          'media_and_observations': 'preserved; no API calls'}))
    elif args.command == 'split':
        records = read_rows(args.manifest)
        first, remaining = split_sources(records, args.first_size, args.seed)
        report = {'seed': args.seed, 'manifest_hash': digest(records)}
        for name, rows in (('first', first), ('remaining', remaining)):
            path = args.output_dir / f'{name}.jsonl'
            if path.exists() and read_rows(path) != rows:
                raise ValueError('Split output contains other examples; use another output directory')
            report[name] = {'examples': len(rows), 'source_videos': len({r['source_video_id'] for r in rows}),
                            'expected_decisions': {v: sum(r['expected_verdict'] == v for r in rows)
                                                   for v in ('real', 'fake')}, 'manifest': str(path)}
        for name, rows in (('first', first), ('remaining', remaining)):
            write_rows(args.output_dir / f'{name}.jsonl', rows)
        write_json(args.output_dir / 'split.json', report)
        print(json.dumps(report, indent=2))
    elif args.command == 'download-media':
        if args.max_new_files < 1:
            raise ValueError('max-new-files must be positive')
        downloads = {}
        for record in read_rows(args.manifest):
            source = record['source_video_id']
            if not args.videos_only:
                for frame in record['frames']:
                    downloads[frame['path']] = ('FakeVV_testset', source + '/' + Path(frame['path']).name)
            if args.videos_only and not record.get('video_path'):
                raise ValueError('videos-only requires video_path for every example')
            if (args.videos or args.videos_only) and record.get('video_path'):
                downloads[record['video_path']] = ('FakeVV_testset_video', source + '.mp4')
        completed = 0
        for destination, (dataset, relative) in downloads.items():
            path = Path(destination)
            if path.is_file():
                continue
            if completed >= args.max_new_files:
                break
            url = f'https://huggingface.co/datasets/fanrui00/{dataset}/resolve/main/{relative}'
            context = ssl.create_default_context(cafile=certifi.where())
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + '.download')
            with urllib.request.urlopen(url, timeout=60, context=context) as response, temporary.open('wb') as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            temporary.replace(path)
            completed += 1
        print(json.dumps({'downloaded': completed, 'missing': sum(not Path(p).is_file() for p in downloads)}))
    elif args.command == 'prepare':
        records = copy.deepcopy(read_rows(args.manifest))
        if args.rpm <= 0:
            raise ValueError('RPM must be positive')
        client = (PacedClient(SoCLaaSClient(model=args.model, max_retries=0), RateLimiter(args.rpm))
                  if args.transcribe or args.read_text else None)
        for index, record in enumerate(records, 1):
            video = record.get('video_path')
            if args.sample_video:
                if not video:
                    raise ValueError('Sampling requires video_path for every record')
                record['frames'], info = sample_frames(video, args.cache_dir, args.frames)
                record['duration_seconds'] = info['duration_seconds']
            elif video:
                record['duration_seconds'] = inspect_video(video)['duration_seconds']
            for frame in record['frames']:
                if not Path(frame['path']).is_file():
                    raise FileNotFoundError(frame['path'])
            if args.transcribe:
                if not video:
                    raise ValueError('Transcription requires video_path')
                record['transcript'] = transcribe_video(video, args.cache_dir, client, args.asr_model)
            if args.read_text:
                record['ocr'] = read_text(client, record['frames'], args.cache_dir)
            print(f"prepare: {index}/{len(records)} {record['sample_id']}", flush=True)
        write_rows(args.output, records)
        print(json.dumps(audit(records), indent=2))
    elif args.command == 'freeze-evidence':
        if args.output.resolve() == args.manifest.resolve():
            raise ValueError('Use a separate output path for frozen evidence')
        result = freeze_evidence(read_rows(args.manifest), args.output, args.cache_dir, args.max_new_samples)
        print(json.dumps(result, indent=2))
    elif args.command == 'run':
        records = select_samples(read_rows(args.manifest), args.sample_id)
        output_dir = args.output_dir or Path('results/video') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        print(f'Results directory: {output_dir.resolve()}', flush=True)
        result = run(records, output_dir, args.condition, args.model,
                     args.router_model, args.cache_dir, args.allow_search, args.allow_asr,
                     args.allow_ocr, args.asr_model, args.max_tools, args.rpm,
                     args.max_output_tokens, args.max_new_samples, dry_run=args.dry_run,
                     with_search=args.with_search, skill_version=args.skill_version)
        print(json.dumps(result, indent=2))
