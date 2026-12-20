"""Release-format regressions with small annotation fixtures; no models or media."""

import csv
import json
from unittest.mock import patch

import pytest

from .annotations import mechanism_supervision, visual_evidence_supervision
from .cli import main
from .data import load_groundlie360, read_rows, write_rows
from .training_data import load_fakevv_grpo_training
from ..learning.audit import audit_splits


def _release_fixture(tmp_path):
    ids = [f'{i:032x}' for i in range(1, 6)]
    metadata, rows = [], []
    for i, sid in enumerate(ids):
        metadata.append({'raw_id': sid, 'title': f'Original {i}', 'fake_title': f'Changed {i}',
                         'captions': 'LEAK_GENERATED_CAPTION', 'abstract': 'LEAK_ORIGINAL_ARTICLE',
                         'time': '2020-01-01 00:00:00'})
        for label, title in (('No', f'Original {i}'), ('Yes', f'Changed {i}')):
            rows.append({'task': 'fakevv', 'image': [f'./{sid}/{sid}_frame_1.png'],
                         'problem': f"The news title is '{title}', is this multimodal content manipulated?",
                         'solution': label + '\nLEAK_GOLD_ENTITY'})
    # Two good sources, one label conflict, one incomplete pair, one held-out source.
    rows[4]['solution'] = 'Yes\nLEAK_GOLD_ENTITY'
    del rows[7]
    rows += [{'task': 'fakett'}, {'task': 'caption'}]
    annotation_path = tmp_path/'grpo.jsonl'
    metadata_path = tmp_path/'metadata.jsonl'
    test_path = tmp_path/'test.json'
    write_rows(annotation_path, rows)
    write_rows(metadata_path, metadata)
    test_path.write_text(json.dumps([{'images': [f'{ids[4]}/frame.png'], 'messages': [
        {'role': 'user', 'content': "The news title is 'Test claim', is this multimodal content manipulated?"},
        {'role': 'assistant', 'content': '<answer>No</answer>'}]}]))
    return (annotation_path, metadata_path, test_path, tmp_path/'videos'), ids


def test_grpo_import_keeps_only_consistent_pairs_and_excludes_held_out_sources(tmp_path):
    args, ids = _release_fixture(tmp_path)
    records, report = load_fakevv_grpo_training(*args)
    assert len(records) == 4
    assert {r['source_video_id'] for r in records} == set(ids[:2])
    assert report['label_conflict_rows'] == 1
    assert report['metadata_test_source_overlap'] == 1
    assert report['rejected_sources'][ids[2]] == ['incomplete_pair', 'label_or_metadata_conflict']
    assert report['rejected_sources'][ids[3]] == ['incomplete_pair']
    assert report['rejected_sources'][ids[4]] == ['held_out_source']
    assert report['verdicts'] == {'real': 2, 'fake': 2}
    assert all(r['split'] == 'train' for r in records)
    assert len({r['sample_id'] for r in records}) == len(records)
    assert not any(token in json.dumps(records) for token in ('LEAK_', 'thinking process'))
    for row in records:
        assert visual_evidence_supervision(row) == ([None, None], [0., 0.])
        assert mechanism_supervision(row) == ([None]*3, [0.]*3)


def test_grpo_selection_is_reproducible_and_does_not_split_a_video(tmp_path):
    args, _ = _release_fixture(tmp_path)
    a, _ = load_fakevv_grpo_training(*args, max_videos=1, seed=7)
    b, _ = load_fakevv_grpo_training(*args, max_videos=1, seed=7)
    assert a == b
    assert len(a) == 2 and {r['expected_verdict'] for r in a} == {'real', 'fake'}
    with pytest.raises(ValueError, match='only 2 checked pairs'):
        load_fakevv_grpo_training(*args, max_videos=3)


def test_grpo_extra_holdout_and_ambiguous_metadata_are_excluded(tmp_path):
    args, ids = _release_fixture(tmp_path)
    metadata = read_rows(args[1])
    metadata[0]['fake_title'] = metadata[0]['title']
    write_rows(args[1], metadata)
    rows, report = load_fakevv_grpo_training(*args)
    assert {r['source_video_id'] for r in rows} == {ids[1]}
    assert 'ambiguous_title_metadata' in report['rejected_sources'][ids[0]]
    holdout = tmp_path/'holdout.jsonl'
    write_rows(holdout, [{'source_video_id': ids[1]}])
    with pytest.raises(ValueError, match='No checked'):
        load_fakevv_grpo_training(*args, exclude_manifests=[holdout])


def test_grpo_audio_is_an_observation_and_must_agree_within_a_pair(tmp_path):
    args, ids = _release_fixture(tmp_path)
    rows = read_rows(args[0])
    for row in rows[:2]:
        row['problem'] = row['problem'].replace(', is this', ", the news audio is 'Same speech', is this")
    write_rows(args[0], rows)
    records, _ = load_fakevv_grpo_training(*args)
    assert [r['transcript']['text'] for r in records if r['source_video_id'] == ids[0]] == ['Same speech']*2
    rows[1]['problem'] = rows[1]['problem'].replace('Same speech', 'Different speech')
    write_rows(args[0], rows)
    records, report = load_fakevv_grpo_training(*args)
    assert 'inconsistent_transcript' in report['rejected_sources'][ids[0]]
    assert {r['source_video_id'] for r in records} == {ids[1]}


def test_grpo_command_exports_checked_manifest_and_audit(tmp_path, capsys):
    args, _ = _release_fixture(tmp_path)
    output = tmp_path/'train.jsonl'
    main(['import-fakevv-grpo', '--annotations', str(args[0]), '--title-metadata', str(args[1]),
          '--official-test-annotations', str(args[2]), '--video-root', str(args[3]),
          '--output', str(output), '--max-videos', '1'])
    assert len(read_rows(output)) == 2
    assert json.loads(output.with_suffix('.audit.json').read_text())['selected_sources'] == 1


def test_training_download_does_not_assume_individual_video_urls():
    with patch('mmmisinfo.video.cli.urllib.request.urlopen') as fetch:
        with pytest.raises(ValueError, match='tar.gz archives'):
            main(['download-media', '--manifest', 'not-read.jsonl', '--hf-split', 'train', '--videos-only'])
        fetch.assert_not_called()


def test_groundlie_large_csv_fields_preserve_labels_spans_and_related_ids(tmp_path):
    path = tmp_path/'groundlie.csv'
    row = {'video_id': '1', 'title': 'A claim', 'first_level_annotation': 'Fake',
           'second_level_annotation': "['contradictory_content', 'unsupported_content']",
           'title_third_level_annotation': "[{'start': 0, 'end': 1, 'entity': 'contradictory'}]",
           'video_scene_segmentation': 'x'*200_000,
           'original_videoid': '[2]', 'evidence_videoid': "['3', 2]", 'debunking_videoid': '[]'}
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    previous = csv.field_size_limit()
    loaded = load_groundlie360(path, tmp_path)
    assert csv.field_size_limit() == previous
    assert loaded[0]['visual_evidence_targets'] == [1., 1.]
    assert loaded[0]['disputed_text_spans']['title_third_level_annotation'] == row['title_third_level_annotation']
    assert loaded[0]['related_video_ids'] == ['2', '3']


@pytest.mark.parametrize('relationships', [('2',), ('aux',)])
def test_related_groundlie_videos_cannot_cross_splits(relationships):
    train = {'sample_id': 'a', 'dataset': 'groundlie360', 'source_video_id': '1', 'related_video_ids': list(relationships)}
    val = {'sample_id': 'b', 'dataset': 'groundlie360', 'source_video_id': '2',
           'related_video_ids': ['aux'] if relationships == ('aux',) else []}
    with pytest.raises(ValueError, match='related_video'):
        audit_splits({'train': [train], 'val': [val]})
