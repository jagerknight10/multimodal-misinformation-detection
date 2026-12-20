"""Commands for dataset audit, media preparation, and video evaluation."""

import argparse
import json
import ssl
import urllib.request
from datetime import datetime
from pathlib import Path

import certifi

from ..benchmark.soclaas import SoCLaaSClient
from .data import (audit, digest, load_fakett, load_fakevv, load_groundlie360, load_ravm,
                   read_rows, select_sources, split_sources, temporal_split,
                   write_json, write_rows, repair_inputs, select_samples)
from .evidence import freeze_evidence
from .media import inspect_video
from .preparation import prepare_records
from .runner import run
from .training_data import load_fakevv_grpo_training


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
    grpo = commands.add_parser('import-fakevv-grpo', help='Import checked FakeVV verdict pairs; exclude auxiliary tasks and test videos')
    grpo.add_argument('--annotations', type=Path, required=True)
    grpo.add_argument('--title-metadata', type=Path, required=True)
    grpo.add_argument('--official-test-annotations', type=Path, required=True)
    grpo.add_argument('--exclude-manifest', type=Path, action='append', default=[])
    grpo.add_argument('--video-root', type=Path, required=True)
    grpo.add_argument('--output', type=Path, required=True)
    grpo.add_argument('--max-videos', type=int)
    grpo.add_argument('--seed', type=int, default=42)
    fakett = commands.add_parser('import-fakett', help='Import FakeTT annotations and optional official split')
    fakett.add_argument('--annotations', type=Path, required=True)
    fakett.add_argument('--video-root', type=Path, required=True)
    fakett.add_argument('--frame-root', type=Path)
    fakett.add_argument('--split-file', type=Path, help='Optional vid_time3_*.txt video ID list')
    fakett.add_argument('--temporal-split-dir', type=Path, help='Optional directory to write 70/15/15 train/val/test.jsonl')
    fakett.add_argument('--output', type=Path, required=True)
    ravm = commands.add_parser('import-ravm', help='Import RAVM (VMD-FACT) with RAVM* deduplication')
    ravm.add_argument('--annotations', type=Path, required=True)
    ravm.add_argument('--video-root', type=Path, required=True)
    ravm.add_argument('--split', choices=['train', 'val', 'validation', 'test'])
    ravm.add_argument('--include-imported', action='store_true', help='Include FakeTT/FMNV rows instead of RAVM*')
    ravm.add_argument('--deduplicate-manifest', action='append', type=Path,
                      help='Exclude rows matching claims/videos in these manifests')
    ravm.add_argument('--output', type=Path, required=True)
    gl360 = commands.add_parser('import-groundlie360', help='Import GroundLie360 with 6-type and temporal spans')
    gl360.add_argument('--annotations', type=Path, required=True)
    gl360.add_argument('--video-root', type=Path, required=True)
    gl360.add_argument('--split', choices=['train', 'val', 'test'])
    gl360.add_argument('--output', type=Path, required=True)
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
    download.add_argument('--hf-split', choices=['test', 'train'], default='test',
                          help='Direct-file test release; train is archive-only and this command rejects it')
    download.add_argument('--videos', action='store_true', help='Also download the raw video files')
    download.add_argument('--videos-only', action='store_true',
                          help='Download only raw videos for prepare --sample-video')
    download.add_argument('--max-new-files', type=int, default=20)
    download.add_argument('--repair', action='store_true', help='Redownload existing unreadable videos')
    download.add_argument('--sample-id', action='append', help='Download only these examples; repeat as needed')
    prepare = commands.add_parser('prepare', help='Prepare local media and optional ASR/text observations')
    prepare.add_argument('--manifest', type=Path, required=True)
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument('--cache-dir', type=Path, default=Path('data/video/cache'))
    prepare.add_argument('--sample-video', action='store_true', help='Sample raw video instead of using released frames')
    prepare.add_argument('--sampling', choices=['midpoint-v1', 'adjacent-pairs-v1'], default='midpoint-v1')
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
    evaluate = commands.add_parser('run', help='Run or resume a condition; retry failed samples on restart')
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
    evaluate.add_argument('--teacher-supervision', action='store_true', help='Request cited findings for audited distillation')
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
    elif args.command == 'import-fakevv-grpo':
        records, report = load_fakevv_grpo_training(args.annotations, args.title_metadata,
            args.official_test_annotations, args.video_root, args.max_videos, args.seed, args.exclude_manifest)
        write_rows(args.output, records)
        write_json(args.output.with_suffix('.audit.json'), report)
        print(json.dumps({k: v for k, v in report.items() if k != 'rejected_sources'}, indent=2))
    elif args.command == 'import-fakett':
        records = load_fakett(args.annotations, args.video_root, args.split_file, args.frame_root)
        write_rows(args.output, records)
        report = audit(records)
        if args.temporal_split_dir:
            splits = temporal_split(records)
            report['temporal_splits'] = {}
            for split_name, split_rows in splits.items():
                split_path = args.temporal_split_dir / f'{split_name}.jsonl'
                write_rows(split_path, split_rows)
                report['temporal_splits'][split_name] = {'examples': len(split_rows), 'path': str(split_path)}
        args.output.with_suffix('.audit.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    elif args.command == 'import-ravm':
        records = load_ravm(args.annotations, args.video_root, split=args.split,
                            exclude_imported=not args.include_imported,
                            deduplicate_manifests=args.deduplicate_manifest)
        write_rows(args.output, records)
        report = audit(records)
        args.output.with_suffix('.audit.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    elif args.command == 'import-groundlie360':
        records = load_groundlie360(args.annotations, args.video_root, split=args.split)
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
        if args.hf_split == 'train':
            raise ValueError('FakeVV training media are stored in tar.gz archives, not individual MP4 URLs. '
                             'Download and extract selected archives on the cluster first.')
        if args.max_new_files < 1:
            raise ValueError('max-new-files must be positive')
        frame_repo = 'FakeVV_trainset' if args.hf_split == 'train' else 'FakeVV_testset'
        video_repo = f'{frame_repo}_video'
        downloads = {}
        for record in select_samples(read_rows(args.manifest), args.sample_id):
            source = record['source_video_id']
            if not args.videos_only:
                for frame in record['frames']:
                    downloads[frame['path']] = (frame_repo, source + '/' + Path(frame['path']).name)
            if args.videos_only and not record.get('video_path'):
                raise ValueError('videos-only requires video_path for every example')
            if (args.videos or args.videos_only) and record.get('video_path'):
                downloads[record['video_path']] = (video_repo, source + '.mp4')
        completed, repaired = 0, 0
        for destination, (dataset, relative) in downloads.items():
            path = Path(destination)
            needs_repair = False
            if path.is_file():
                if not args.repair or dataset != video_repo:
                    continue
                try:
                    inspect_video(path)
                    continue
                except (ValueError, OSError):
                    needs_repair = True
            if completed >= args.max_new_files:
                break
            url = f'https://huggingface.co/datasets/fanrui00/{dataset}/resolve/main/{relative}'
            context = ssl.create_default_context(cafile=certifi.where())
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.stem + '.download' + path.suffix)
            with urllib.request.urlopen(url, timeout=60, context=context) as response, temporary.open('wb') as stream:
                expected_size = response.headers.get('Content-Length') if hasattr(response, 'headers') else None
                downloaded_size = 0
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
                    downloaded_size += len(chunk)
            if expected_size and downloaded_size != int(expected_size):
                raise OSError(f'Incomplete download: {path}; expected {expected_size}, received {downloaded_size} bytes')
            if dataset == video_repo:
                inspect_video(temporary)
            temporary.replace(path)
            completed += 1
            repaired += int(needs_repair)
        print(json.dumps({'downloaded': completed, 'repaired': repaired,
                          'missing': sum(not Path(p).is_file() for p in downloads)}))
    elif args.command == 'prepare':
        if args.output.resolve() == args.manifest.resolve():
            raise ValueError('Use a separate output path for prepared inputs')
        result = prepare_records(read_rows(args.manifest), args.output, args.cache_dir,
                                 args.sample_video, args.frames, args.transcribe, args.read_text,
                                 args.model, args.asr_model, args.rpm, sampling=args.sampling)
        print(json.dumps(result, indent=2))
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
                     with_search=args.with_search, skill_version=args.skill_version,
                     teacher_supervision=args.teacher_supervision)
        print(json.dumps(result, indent=2))
