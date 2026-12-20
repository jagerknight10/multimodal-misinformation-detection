# DSVA learning pipeline

Large video downloads, model-weight downloads, GPU checks, and training belong on the cluster. On 20 December 2026 the user authorised temporary local downloads and checks of files below 200 MB, followed by deletion. Annotation checks and small parser fixtures can run locally. Model execution and training checks remain on the cluster.

The primary model is Qwen2.5-VL with a claim-conditioned window selector, DSVA and LoRA. Qwen3-VL and D-SEGN are outside this implementation. Prediction improvements remain an experimental question.

## Corrected supervision

The manifest separates these fields:

| Field | Meaning | Unknown value |
|---|---|---|
| `expected_verdict` | Whether the claim-media report is real or fake | Not permitted for supervised rows |
| `mechanism_targets` | Three deception targets: textual, visual-forensic, cross-modal | `null` for each unknown target |
| `mechanism_weights` | Reliability of each known target | `0` |
| `visual_evidence_targets` | Independent contradiction and unsupported-content targets | `[null, null]` |
| `visual_evidence_weights` | Reliability of the two visual targets | `[0, 0]` |
| `scan_cache_path` | Version 2 scan cache for learned window selection | Required when selection is enabled |
| `visual_manipulation_target` | Known synthesis or visual manipulation, independent of truth | `null` |
| `visual_synthesis`, `visual_edit` | Optional separate provenance annotations | `null` |
| `authentic_pixels` | Optional explicit provenance annotation | `null` |
| `audio_manipulation` | Annotation of audio manipulation; not a visual target | No acoustic detector is implemented |
| `temporal_annotation_kind` | `visual_manipulation` or `cross_modal_conflict` | Omit if no relevant interval annotation exists |
| `verified_explanation` | Independently verified training rationale | Omit |

A real verdict does not imply authentic pixels. A false verdict does not imply a local visual anomaly. A router selection is a request for a check, not a confirmed mechanism. Unrecognised mechanism categories remain unknown.

Verdict, explanation, mechanism, and temporal losses are separate. Unknown mechanism labels do not remove the example from verdict learning. Grounded explanations can remain active when mechanism labels are unknown. Soft mechanism labels use independent reliability weights. Orthogonality is an optional regularizer, disabled by default; it does not prove disentanglement.

## Video processing

The selector reads compact, banner-masked scan features and a mean claim embedding. It chooses source anchors before the source video is decoded for Qwen. Eight anchors normally produce sixteen adjacent source frames. A biased soft-feature proxy connects the loss to the same candidate windows during training. This approximates the discrete selection gradient. It needs a cluster gradient check and comparison against uniform sampling.

The selected windows retain source indices and times computed from source frame rate. Variable-frame-rate recordings need a decoder-timestamp audit before precise localization claims. Native-resolution OCR is collected on the scan candidates. Selection and uniform-sampling controls use that same candidate pool, so OCR boxes align with the anchors. Masks are pooled across each adjacent pair. There is no optical-flow tracker or guarantee of correct text origin.

The small banner classifier uses synthetic word-sized positives and matched negative sizes. Conservative moving OCR detections from training clips supply additional weak scene-text negatives. They can contain moving overlays. Audit this boundary on held-out clips. An optional training-only audited-box file remains supported. The scan job never trains this helper implicitly.

In pixel-mask mode, native video tokens before the visual boundary come from masked frames. In-scene OCR and the claim precede `<|vis_status|>`. Overlay text, speech and search follow it. The optional original-view forensic summary also follows it. Feature-mask mode remains an ablation and does not expose the visual-evidence head as a clean-scene measurement.

The two visual outputs are independent scores for contradictory and unsupported content. Both may apply to different clauses. Generic B-roll can be truthful or false. Unknown labels stay unknown. The null score uses the same sigmoid definition for loss and output. It is an auxiliary unsupported-content score, without an automatic resampling or abstention policy.

The context temporal loss requires an actual conflict-interval annotation. A cross-modal flag, including FakeVV title changes or GroundLie360 unsupported content, does not create a positive interval target. Explicit visual-provenance supervision remains available for the optional forensic branch.

Occlusion stability defaults to zero. `--lambda-occlusion-stability` is an alias for `--lambda-banner-inv`. If enabled with `--banner-aug-prob`, it matches adapter summaries under an extra grey mask. It does not demonstrate resistance to misleading banner text. A random mask can remove valid evidence, so evaluate this optional regularizer separately. There is no second paired 7B training pass.

Context dropout also defaults to zero. When enabled on a visually labelled example, the dropped example trains visual auxiliary objectives only. Its verdict, mechanism and explanation losses are masked so missing search/audio cannot supervise unsupported findings.

Mean claim embeddings remain the lightweight relevance query. Full ordered claim tokens reach Qwen for reasoning. The mean query loses word order, which remains a limitation to test.

Keep the current Qwen features and single relaxation temperature for the first experiment. The temperature controls the soft backward approximation. Hard training choices use scores plus fixed Gumbel noise, and evaluation uses deterministic top-k. A second sampling temperature is optional. The exact cached-feature gradient proxy is an experimental adaptation, not a reproduction of Q-Frame.

## Cluster workflow

Run all commands in this section on the cluster.

Install `.[learning,ocr]` and `pytest` on a CPU compute node. Stage Qwen and EasyOCR weights on the cluster before the offline GPU jobs. Transformers is pinned to 5.15.0 because the wrapper uses its model API. The local verification environment used PyTorch 2.13.0; CUDA execution and peak GPU memory still need cluster validation. Do not assume a 24 GB GPU will fit a full training step.

Prepare raw data and stage the Qwen model weights on the cluster using the applicable dataset access conditions. Use official training, validation, and test membership. A `--split` request fails if annotation rows have no split membership; it never selects the same unsplit rows for both train and test.

1. Prepare frames with the same sampling method used by the student:

   ```bash
   python3 -m mmmisinfo.video prepare --manifest train.jsonl --output train_prepared.jsonl --sample-video --sampling adjacent-pairs-v1 --frames 16 --transcribe --read-text
   ```

2. Freeze retrieval, then filter it before either teacher or student use:

   ```bash
   python3 -m mmmisinfo.video freeze-evidence --manifest train_prepared.jsonl --output train_unfiltered.jsonl
   python3 -m mmmisinfo.learning filter-evidence --manifest train_unfiltered.jsonl --output train_frozen.jsonl
   ```

   Known publication cutoffs are strict. Undated and later evidence is removed from both inline passages and frozen search. Raw search traces are removed from the filtered snapshot. Missing publication times are explicitly reported as retrospective verification. Publication-date filtering does not prove that a page's current text existed at the cutoff.

3. Generate cited teacher findings on training rows only:

   ```bash
   python3 -m mmmisinfo.video run --manifest train_frozen.jsonl --output-dir teacher_train --condition routed --skill-version v2 --model qwen3-vl:32b --max-tools 0 --teacher-supervision
   ```

   Teacher rows retain an evidence hash bound to the claim, observations, and actual local media bytes. Filtering, changing a claim, or replacing media invalidates the old teacher input association.

4. Review a small training-only sample before assigning teacher reliability. A calibration audit row has this form:

   ```json
   {"sample_id":"training-id","split":"train","review_source":"human","group":"explanation","correct":true}
   ```

   Use groups `explanation`, `textual`, `visual_forensic`, and `cross_modal`. The calibration uses a Beta(1,1) estimate with at least five reviewed examples per group. The teacher's stated confidence is not used. Citation presence checks reference validity; it does not establish factual correctness by itself.

   ```bash
   python3 -m mmmisinfo.learning calibrate-teacher --audits calibration_audit.jsonl --output reliability.json
   python3 -m mmmisinfo.learning export-distill --manifest train_frozen.jsonl --teacher-jsonl teacher_train/routed.jsonl --calibration reliability.json --output train_distill.jsonl
   ```

   An optional `--teacher-audit` file supplies per-example human reviews with `sample_id`, `split: "train"`, `review_source: "human"`, the current `evidence_hash`, and `explanation_verified: true` and/or reviewed `mechanism_targets`. It is separate from the grouped calibration file.

   Without an eligible grounded explanation, the row still supplies its verdict and any independent annotations. The exporter does not invent a filler rationale. Rebuild legacy distillation files from the prepared source manifest; old route-derived labels are not migrated silently.

   The preparation script accepts calibration as argument 6. Without calibration it exports verdicts and independent annotations with zero teacher weights and prints a notice. Per-example audits remain available through `export-distill --teacher-audit`. Teacher explanations are optional for the first selector experiment. Recheck visual findings before reusing them when selected windows change.

5. Check source, event, content, and near-duplicate overlap before training:

   ```bash
   python3 -m mmmisinfo.learning fingerprint-media --manifest train_distill.jsonl --output train_checked.jsonl
   python3 -m mmmisinfo.learning fingerprint-media --manifest val_frozen.jsonl --output val_checked.jsonl
   python3 -m mmmisinfo.learning preflight --train-manifest train_checked.jsonl --val-manifest val_checked.jsonl --test-manifest test_checked.jsonl --output preflight.json
   ```

   Fingerprint the test manifest in the same way. Exact content overlaps stop the run. Perceptual matches are approximate candidates for review, not automatic deletions. Event overlaps require an explicit `--allow-event-overlap` when reproducing a protocol that permits them. Review the recorded supervision coverage: verdict-only rows do not establish forensic or mechanism accuracy.

6. Complete the scan preparation described below for each split. Make `logs/` before submitting jobs. Run the short GPU check first:

   ```bash
   mkdir -p logs
   sbatch scripts/slurm/00_check_learning_gpu.sbatch train_scanned.jsonl val_scanned.jsonl output/dsva_gpu_check Qwen/Qwen2.5-VL-7B-Instruct output/banner_clf.pt
   ```

   Supply scanned manifests and the fixed banner checkpoint. The job first runs the offline component tests and the checkpoint-resume test on the cluster. The component tests check that verdict loss reaches the selector independently of auxiliary losses. It then runs two real-backbone steps with `--check-gradients`, which requires finite, nonzero LoRA, DSVA, selector, and frame-score gradients and no gradients on frozen parameters. This diagnostic is off during ordinary training. Each selected smoke-training example must have more than eight scan candidates so selection has an actual choice. The job reloads the checkpoint for evaluation and fails if either prediction is invalid or selected source indices are missing. Inspect the component gradient norms, elapsed time, and peak GPU memory before a full allocation. These checks establish execution and gradient flow; they do not establish useful frame selection. Then compare an ordinary LoRA control with DSVA using the same candidate frame pool, training examples, evidence and seeds. The selector changes which windows are read. Report that difference and the cost of the scan. Add a uniform-window DSVA control to isolate selection.

   ```bash
   python3 -m mmmisinfo.learning train --train-manifest train_scanned.jsonl --val-manifest val_scanned.jsonl --output-dir output/lora_control --lora-only --banner-classifier output/banner_clf.pt
   python3 -m mmmisinfo.learning train --train-manifest train_scanned.jsonl --val-manifest val_scanned.jsonl --output-dir output/dsva --banner-classifier output/banner_clf.pt --no-forensic-stream --use-temporal-selector
   ```

   LoRA-only mode trains no DSVA or attribution-head parameters. Use separate output paths for controls. Checkpoints include adapter weights, optimizer, scheduler, scaler, RNG state, preprocessing, and a deterministic data cursor. Resume with `--resume-from output/dsva/last` and the original settings.

   The training Slurm script accepts an optional resume checkpoint as argument 6, after the base model. For example, use the original manifests and output directory with arguments `train_scanned.jsonl val_scanned.jsonl output/dsva output/banner_clf.pt Qwen/Qwen2.5-VL-7B-Instruct output/dsva/last`. Keep the original training settings when resuming.

7. Evaluate the selected checkpoint on the untouched test set:

   ```bash
   python3 -m mmmisinfo.learning eval --manifest test_scanned.jsonl --checkpoint-dir output/dsva/best --banner-classifier output/banner_clf.pt --output results/dsva_test.jsonl
   ```

   Evaluation inherits training preprocessing. Invalid outputs remain invalid and count against full-cohort accuracy. Known, independent labels are used for mechanism metrics; unknown or teacher-only labels are excluded. Saved valid predictions resume without repeat inference when the model and inputs match.

## Grounding and dataset limits

GroundLie360 import supports the official CSV field names, large scene/transcript fields, title-span annotations and related-video IDs. Related source or auxiliary video IDs cannot cross splits. The released CSV does not contain train/val/test membership. Create and record a partition that preserves related-video groups before calling an importer with `--split`; the paper's 70/15/15 ratio alone does not supply its exact membership. Speech intervals are not visual manipulation intervals. Explicit second-based visual intervals are supported; frame-index/scene-transition conversion requires source timing and the official task protocol. The reported interval IoU is a sampled-window diagnostic, not the paper's official temporal-edit F1. POVFNDB key-element locations are not anomaly masks.

RAVM audio manipulation is recorded separately. This model processes video, OCR, and speech text; it has no acoustic forgery detector. Validate the released RAVM schema and provenance fields before making dataset-wide attribution claims.

### Checked FakeVV training import

Use `import-fakevv-grpo` for the released `grpo_train_data.jsonl`. The older `import-fakevv` command expects the test-set message schema. The training file mixes FakeVV, FakeTT, FakeSV, captioning and OCR tasks. Its FakeVV rows include label conflicts, so passing it directly to training is unsafe. See the [release audit](../../reports/video_extension/training_data_audit_2026-12-20.md).

```bash
python3 -m mmmisinfo.video import-fakevv-grpo \
  --annotations grpo_train_data.jsonl \
  --title-metadata caption_metadata.jsonl \
  --official-test-annotations fakevv_test_data.json \
  --video-root data/video/FakeVV/train_videos \
  --max-videos 2500 --seed 42 \
  --output train_fakevv_candidates.jsonl
```

This example checks 2,500 complete source pairs; it does not download their videos or select the final study cohort. The importer excludes non-FakeVV tasks, every official test source, incomplete pairs and sources with conflicting title labels. Labels are never flipped to match the metadata. It retains provided speech where present. It does not import generated captions, source articles, solution entity strings, reasoning traces or visual/forensic labels. The audited release has 4,847 eligible pairs. Its title metadata also includes all 997 test videos and must not be treated as training-only metadata. The CoT rationale importer remains outside this change.

Training videos are distributed in large `.tar.gz` archives. `download-media --hf-split train` now stops before requesting nonexistent individual MP4 URLs. Archive selection, member layout, actual video overlap and extraction still need a cluster check. Sampling random video IDs across the entire repository can require reading many archives; inspect a bounded archive pool before fixing the final subset. Keep video pairs together and record any held-out validation membership explicitly.

## Verification

The implementation was checked with synthetic frames and a tiny randomly initialised Qwen model before the cluster-only instruction. Those checks included gradients, checkpoint resumption, and the LoRA control. No pretrained weights or dataset files were downloaded, and no full-model training was started. Future training tests, including synthetic training integration tests, must run on the cluster.

Static local checks:

```bash
python3 -m compileall -q mmmisinfo/learning mmmisinfo/video
python3 -m mmmisinfo.learning --help
bash -n scripts/slurm/*.sbatch
```

## Scan preparation for the revised model

Run these commands on the cluster after making source-separated manifests. Training records must explicitly have `split` set to `train`. Fix the banner checkpoint before scanning validation or test data. The standard backend is EasyOCR. Its weights must already be cached for offline jobs.

```bash
python3 -m mmmisinfo.learning train-banner-clf --manifest train_frozen.jsonl --output output/banner_clf.pt --ocr-backend easyocr
sbatch scripts/slurm/01b_scan_and_banner_gpu.sbatch train_frozen.jsonl train_scanned.jsonl data/video/scan_train output/banner_clf.pt
sbatch scripts/slurm/01b_scan_and_banner_gpu.sbatch val_frozen.jsonl val_scanned.jsonl data/video/scan_val output/banner_clf.pt
```

For a teacher-labelled training manifest, scan that training manifest instead. The cache stores video and banner hashes, encoder revision, resolution, scan rate and OCR backend. A changed cache configuration triggers a rebuild. Any failed scan stops the job and records its cause in the output manifest. Training with `--use-temporal-selector` requires complete caches and source videos.

Preflight reports positive, negative and unknown visual-label coverage by split and dataset. Mix GroundLie360 with FakeVV for the visual-evidence experiment. Use `--lambda-visual-evidence 0` in a FakeVV-only ablation. The training subset size and dataset mixture remain experiment choices.

```bash
python3 -m mmmisinfo.learning train --train-manifest train_scanned.jsonl --val-manifest val_scanned.jsonl --output-dir output/dsva_selected --banner-classifier output/banner_clf.pt --no-forensic-stream --use-temporal-selector --lambda-occlusion-stability 0 --context-dropout-prob 0
```

Pass the same classifier with `eval --banner-classifier`. Its hash is saved in the checkpoint. Evaluation identity also includes scan-cache bytes. Use a new output file after changing preprocessing. Exact optimizer resumption preserves its recorded inputs and configuration. New experiments use separate output directories.

## Paired banner evaluation

On an evaluation subset, add `evaluation_banner_text` to each record with a checked conflicting banner. Keep the target claim fixed. Rendering produces clean, blank-banner and text-banner conditions using the same codec. It retains frozen speech/search and reruns OCR through the normal scan path. Do not use the synthetic boxes as oracle detector inputs.

```bash
python3 -m mmmisinfo.learning make-banner-pairs --manifest banner_eval_sources.jsonl --video-dir data/video/banner_eval --output banner_eval_pairs.jsonl
sbatch scripts/slurm/01b_scan_and_banner_gpu.sbatch banner_eval_pairs.jsonl banner_eval_scanned.jsonl data/video/banner_scan output/banner_clf.pt
python3 -m mmmisinfo.learning eval --manifest banner_eval_scanned.jsonl --checkpoint-dir output/dsva_selected/best --banner-classifier output/banner_clf.pt --output results/banner_eval.jsonl
```

The summary gives accuracy for each condition, errors introduced by text among blank-banner-correct cases, and groups correct in all conditions. Invalid predictions count as errors. The blank banner has the same background color and area as the text banner. This helps isolate text effects from occlusion. Visual labels on altered clips are left unknown because a banner can cover deciding evidence. These commands write videos and run inference only on the cluster. Rendering replaces the audio stream, while verification uses the same saved transcript in every condition. Verify that each edited example preserves the intended target-claim task.

## Local verification without training

The new control-flow suite uses mocked neural components and mock media calls. It covers selected source indices, clean native tokens, missing scans, cache changes, dropout masks, null scores, helper split checks and paired metrics.

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest -q -p no:cacheprovider mmmisinfo/learning/test_revision_wiring.py
```

Model and media checks in `test_v2_components.py` require `DSVA_RUN_CLUSTER_TESTS=1`. Run them on the cluster. The older integration test files also contain training and media preparation. Do not run their full suites locally.
