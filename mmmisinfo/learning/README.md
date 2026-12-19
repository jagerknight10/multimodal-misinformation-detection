# DSVA learning pipeline

Dataset downloads, model-weight downloads, data preparation, GPU checks, and training belong on the cluster. Do not run them in the local workspace. Local checks are limited to static checks and tests that do not train a model.

The primary model is Qwen2.5-VL with DSVA and LoRA. Qwen3-VL and D-SEGN are outside this implementation. Prediction improvements remain an experimental question.

## Corrected supervision

The manifest separates these fields:

| Field | Meaning | Unknown value |
|---|---|---|
| `expected_verdict` | Whether the claim-media report is real or fake | Not permitted for supervised rows |
| `mechanism_targets` | Three deception targets: textual, visual-forensic, cross-modal | `null` for each unknown target |
| `mechanism_weights` | Reliability of each known target | `0` |
| `visual_manipulation_target` | Known synthesis or visual manipulation, independent of truth | `null` |
| `visual_synthesis`, `visual_edit` | Optional separate provenance annotations | `null` |
| `authentic_pixels` | Optional explicit provenance annotation | `null` |
| `audio_manipulation` | Annotation of audio manipulation; not a visual target | No acoustic detector is implemented |
| `temporal_annotation_kind` | `visual_manipulation` or `cross_modal_conflict` | Omit if no relevant interval annotation exists |
| `verified_explanation` | Independently verified training rationale | Omit |

A real verdict does not imply authentic pixels. A false verdict does not imply a local visual anomaly. A router selection is a request for a check, not a confirmed mechanism. Unrecognised mechanism categories remain unknown.

Verdict, explanation, mechanism, and temporal losses are separate. Unknown mechanism labels do not remove the example from verdict learning. Grounded explanations can remain active when mechanism labels are unknown. Soft mechanism labels use independent reliability weights. Orthogonality is an optional regularizer, disabled by default; it does not prove disentanglement.

## Video processing

Raw videos take priority over old frame caches. The sampler selects adjacent source-frame pairs across the video. Residuals use adjacent frames, and sampled windows retain their exact timestamps. Temporal differences across distant sampled windows are disabled. Sparse or undated caches remain usable for classification, but do not supply invented timestamps or adjacent-frame residuals.

The default `pixel-mask` context path obscures overlay patches before a separate frozen visual encoding. The original frames remain available for forensic processing. OCR text remains a separate, unverified assertion channel. The context conflict head is conditioned on the final multimodal prompt state, so its output can depend on the claim and evidence.

Original video tokens are retained by default. This is intentional and does not establish that the whole verifier is independent of overlays. Compare `--context-encoding feature-mask` and `--no-native-video-tokens` on the cluster. Overlay detection remains a heuristic; a static sign can resemble an overlay, and moving overlays can be missed. Audit masks before making robustness claims.

Synthetic splice augmentation is off by default. When enabled, it supervises an auxiliary visual branch only. It does not change the host verdict, transcript, OCR, or verification rationale.

## Cluster workflow

Run all commands in this section on the cluster.

Install the project with its learning dependencies in a cluster environment. Transformers is pinned to 5.15.0 because the wrapper uses its model API. The local verification environment used PyTorch 2.13.0; CUDA execution and peak GPU memory still need cluster validation. Do not assume a 24 GB GPU will fit a full training step.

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

   The preparation script `scripts/slurm/01_prepare_and_distill.sbatch` accepts a calibration JSON as argument 6 and an optional per-example audit JSONL as argument 7. If a teacher directory is supplied without either review file, the job generates teacher outputs and stops before export. Complete the review and run the export command above. With no teacher directory, the script exports dataset verdicts and available independent annotations.

5. Check source, event, content, and near-duplicate overlap before training:

   ```bash
   python3 -m mmmisinfo.learning fingerprint-media --manifest train_distill.jsonl --output train_checked.jsonl
   python3 -m mmmisinfo.learning fingerprint-media --manifest val_frozen.jsonl --output val_checked.jsonl
   python3 -m mmmisinfo.learning preflight --train-manifest train_checked.jsonl --val-manifest val_checked.jsonl --test-manifest test_checked.jsonl --output preflight.json
   ```

   Fingerprint the test manifest in the same way. Exact content overlaps stop the run. Perceptual matches are approximate candidates for review, not automatic deletions. Event overlaps require an explicit `--allow-event-overlap` when reproducing a protocol that permits them. Review the recorded supervision coverage: verdict-only rows do not establish forensic or mechanism accuracy.

6. Make `logs/` before submitting jobs. Run the short GPU check first:

   ```bash
   mkdir -p logs
   sbatch scripts/slurm/00_check_learning_gpu.sbatch train_checked.jsonl val_checked.jsonl output/dsva_gpu_check
   ```

   Inspect finite losses, gradients, generation, elapsed time, and peak GPU memory before a full allocation. Then compare an ordinary LoRA control with DSVA using identical training examples, frames, evidence, and seeds:

   ```bash
   python3 -m mmmisinfo.learning train --train-manifest train_checked.jsonl --val-manifest val_checked.jsonl --output-dir output/lora_control --lora-only
   python3 -m mmmisinfo.learning train --train-manifest train_checked.jsonl --val-manifest val_checked.jsonl --output-dir output/dsva
   ```

   LoRA-only mode trains no DSVA or attribution-head parameters. Use separate output paths for controls. Checkpoints include adapter weights, optimizer, scheduler, scaler, RNG state, preprocessing, and a deterministic data cursor. Resume with `--resume-from output/dsva/last` and the original settings.

7. Evaluate the selected checkpoint on the untouched test set:

   ```bash
   python3 -m mmmisinfo.learning eval --manifest test_checked.jsonl --checkpoint-dir output/dsva/best --output results/dsva_test.jsonl
   ```

   Evaluation inherits training preprocessing. Invalid outputs remain invalid and count against full-cohort accuracy. Known, independent labels are used for mechanism metrics; unknown or teacher-only labels are excluded. Saved valid predictions resume without repeat inference when the model and inputs match.

## Grounding and dataset limits

GroundLie360 import supports the official CSV field names and retains its original scene-transition annotations. Speech intervals are not visual manipulation intervals. Explicit second-based visual intervals are supported; frame-index/scene-transition conversion requires source timing and the official task protocol. The reported interval IoU is a sampled-window diagnostic, not the paper's official temporal-edit F1. POVFNDB key-element locations are not anomaly masks.

RAVM audio manipulation is recorded separately. This model processes video, OCR, and speech text; it has no acoustic forgery detector. Validate the released RAVM schema and provenance fields before making dataset-wide attribution claims.

## Verification

The implementation was checked with synthetic frames and a tiny randomly initialised Qwen model before the cluster-only instruction. Those checks included gradients, checkpoint resumption, and the LoRA control. No pretrained weights or dataset files were downloaded, and no full-model training was started. Future training tests, including synthetic training integration tests, must run on the cluster.

Static local checks:

```bash
python3 -m compileall -q mmmisinfo/learning mmmisinfo/video
python3 -m mmmisinfo.learning --help
bash -n scripts/slurm/00_check_learning_gpu.sbatch scripts/slurm/01_prepare_and_distill.sbatch scripts/slurm/02_train_dsva_gpu.sbatch scripts/slurm/03_eval_dsva_gpu.sbatch
```
