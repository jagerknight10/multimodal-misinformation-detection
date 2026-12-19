# DSVA implementation record

Status: the user authorised implementation of the review fixes. Dataset downloads, preparation, real-backbone checks, and training must run on the cluster. Do not run further training tests locally.

Objective: a learned video processing model based on DSVA. D-SEGN and alternative architectures are outside the current scope.

## Cluster readiness follow-up on 20 December 2026

Keep Qwen scan features, the current discrete selection, and one relaxation temperature for the first experiment. A second sampling temperature is optional. Temperature placement in a straight-through relaxation is not by itself a bug. The cached-feature gradient proxy remains an experimental adaptation and is not presented as Q-Frame's training method or established SOTA.

The cluster smoke job now runs the guarded component tests and checkpoint-resume test, then requires finite nonzero LoRA, DSVA, selector and selected-score gradients in two real-backbone steps. The component test checks the verdict gradient independently of auxiliary losses. Smoke-training rows need more than eight scan candidates. The job also checks reloaded-checkpoint generation and rejects invalid predictions or absent selected source indices. The full training script accepts a resume checkpoint as argument 6. These checks are prepared for the cluster; they have not been run locally.

Local follow-up verification: 34 relevant tests passed and 3 cluster-only tests were skipped. The checks used mocked model/media calls, annotation fixtures and supplied gradient values. No model was constructed, run or differentiated. Twenty Python files and the embedded smoke-job Python parsed, all five Slurm scripts passed shell syntax checks, and Git whitespace checks passed. The dispatch checks also caught and fixed an empty-array issue in the smoke job on older Bash. No data or model weights were downloaded, and no preprocessing or training ran locally. Latest changes still need to be committed and pushed before the cluster pull.

## Revised implementation follow-up on 19 December 2026

The user approved the lighter fixes after the v2 code review. The implementation now chooses source windows before decoding them for the verifier. The selector uses a biased soft-feature proxy for training. It does not differentiate through video decoding. The mean claim embedding remains the relevance query, and Qwen reads the complete ordered claim.

Native visual tokens before the visual-status boundary use masked frames. Original-view forensic summaries remain optional and follow the boundary. Context localization requires interval labels. Unsupported-content and title-mismatch labels no longer create positive conflict intervals.

Scan failures now stop the job with per-example causes. Required scans and source videos are checked. OCR boxes retain source identity, and uniform controls use the same scan candidate pool as learned selection. The scan job requires an explicitly trained banner checkpoint and cannot create one from validation or test clips.

The helper uses synthetic word-sized positives with matched negative sizes. Conservative moving OCR detections from training clips supply weak scene-text negatives. Stationary-sign annotations remain optional. These automatic negative labels can be wrong and need a held-out quality audit.

Occlusion stability defaults to zero and has a descriptive CLI alias. It adds no paired 7B training pass. Paired evaluation renders clean, blank-banner and text-banner versions with the same codec. The blank banner matches background color and area. The target claim, transcript and frozen search remain fixed. Altered visual labels stay unknown when occlusion can remove evidence. This test requires checked conflicting banner text and runs only on the cluster.

Context dropout defaults to zero. If enabled, affected examples train visual auxiliary objectives without verdict, mechanism or explanation loss. The new preflight output reports visual-label coverage. A FakeVV-only ablation can disable visual-evidence loss.

Cache metadata checks video and classifier identity, encoder revision/dtype, resolution, scan rate and supplied OCR. Source hashes are reused within a process while size and modification time remain unchanged. New preprocessing uses a new evaluation output. Exact optimizer resumption still preserves its recorded inputs. Existing scan caches need a rebuild through scan-videos.

Local verification completed with 21 passing tests and 3 cluster-only tests skipped. Two cache tests were repeated after the hash lookup optimization. Twenty Python files parsed, five Slurm scripts passed shell syntax checks, and four Slurm command-dispatch cases passed with Python execution mocked. No dataset or model weights were downloaded. No media was prepared, no model was trained, and no model backward pass was run. Real-backbone gradients, memory, runtime, checkpoint equivalence and natural-video mask quality remain cluster checks.

The Fact-R1 trace importer is still outside this change. No dataset files or training jobs were started. The review findings below and in the v2 review describe their earlier implementation state.

Training handoff preparation (2026-12-19): align the wrapper's orthogonality default with the training CLI (`0.0`); let the preparation job accept calibration and human-audit files, and stop before teacher export when neither is supplied. Add the Serper key placeholder to `.env.example` and exclude local output, logs, and model-cache directories from Git. Only static and mocked checks are run locally. The Fact-R1 training trace importer remains pending; this handoff does not add that dataset to training.

Handoff checks: 21 Python files parsed, all four Slurm scripts passed shell syntax checks, and seven preparation-script cases passed with Python commands mocked. Project metadata parsed, the scoped credential-pattern scan was clear, and Git excludes the local environment, output, log, and model-cache paths. These checks did not load a model, process dataset media, or run training.

Implemented:

1. Separate verdicts, visual provenance, audio annotations, and deception mechanisms. Preserve unknown labels. Do not infer camera pixels from a real verdict.
2. Remove verdict-driven visual anomaly targets. Apply each temporal loss only with the relevant supervision. Condition context conflict scores on the multimodal prompt.
3. Separate verdict and explanation token losses. Retain grounded explanations when mechanisms are unknown. Use calibrated soft mechanism targets from findings, not router choices. Preserve independent label sources for evaluation.
4. Add separate pixel-masked context encoding and retain feature masking as a comparison. Keep native video tokens by default and expose a control that removes them. This is an information-path correction and experimental option, not a proven accuracy gain.
5. Sample adjacent raw-frame pairs with exact times. Remap OCR boxes by timing. Disable false residuals and localisation claims from sparse or undated caches. Encode nonuniform window times in video positions.
6. Filter evidence before teacher generation. Apply strict known cutoffs to inline and frozen evidence. Remove unfiltered trace payloads. Bind supervision to the claim, observations, and media bytes.
7. Reject split requests without membership. Check source, event, exact-content, and approximate perceptual overlap. Preserve legitimate multiple claims for one video within a split.
8. Keep malformed generation invalid. Count failures in full-cohort metrics. Exclude unknown or teacher-only mechanism labels from independent metrics. Keep diagnostic interval IoU separate from official grounding scores.
9. Correct partial gradient accumulation and fp16 LoRA master weights. Save optimizer, scheduler, scaler, RNG state, preprocessing, and data position. Checkpoint resumption matched uninterrupted synthetic training in the engineering checks.
10. Pin the tested Transformers API. Record the base model revision. Add a LoRA-only control, dataset preflight commands, and a bounded cluster GPU check.
11. Import GroundLie360 CSV field names and retain scene annotations without treating false-speech intervals as visual masks. Keep RAVM audio manipulation separate from visual targets.
12. Update the active proposal and cluster run guide.

Verification completed before the cluster-only instruction: 97 checks passed, plus 27 subtests. They used synthetic inputs and a tiny randomly initialised model. No dataset files or pretrained model weights were downloaded. After the instruction, checks were limited to syntax, shell validation, and mocked CLI dispatch; no further training was run.

Still required on the cluster: actual release-file checks, a small human supervision/mask audit, the two-example real-backbone GPU check, measured memory and runtime, and the controlled LoRA-versus-DSVA experiment. These are experiment steps, not completed performance results.

See the [run guide](../../mmmisinfo/learning/README.md), [current proposal](iccv_ml_approaches_design.md), and [original review](learning_proposal_review_2026-12-18.md).

## Dataset explanation check — 2026-12-19

This check read online release documentation, papers, and the GroundLie360 CSV header. No dataset files, media, or model weights were saved locally. No training was run.

| Dataset | Available explanation supervision |
|---|---|
| FakeTT | The [official documented schema](https://github.com/ICTMCG/FakingRecipe/blob/main/README.md) has verdicts and metadata, with no rationale field. Snopes-based collection does not establish that the released rows include article explanations. |
| FakeVV / Fact-R1 | The [official training release](https://github.com/zfr00/Fact-R1/blob/main/README.md) links separate annotations. Its [release file list](https://huggingface.co/datasets/fanrui00/fact-r1-train-jsons/commit/648bc8c9d6866258d61555fcfde694c9a1823eb3) includes `long_cot_data.json`, `long_cot_data_urls.json`, and `dpo_train_data.json`. The [paper, Section 4.1](https://arxiv.org/html/2505.16836v3#S4.SS1), describes DeepSeek-R1 traces generated from captions and transcripts, filtered by verdict and manipulated entity. These are generated supervision, not independently verified human rationales. Individual training traces have not been inspected in this check. |
| GroundLie360 | The [released CSV header](https://github.com/yangbingjian/GroundLie360/blob/main/dataset/data.csv) has types, false-speech content, locations, scene annotations, and related-video IDs, but no free-text rationale field. The [paper](https://arxiv.org/html/2509.08008v1) discusses annotator justifications; that does not establish a released rationale corpus. Structured grounding can support short factual targets after annotation checks. |
| RAVM | The release site could not be accessed during this check. Availability of reusable explanation traces remains unconfirmed. Do not infer trace availability from the IEEG training method. |

Pending, not implemented: a dedicated importer for the Fact-R1 training trace format. The current FakeVV importer accepts verdict-only answers and must not be used as a trace importer. Inspect training samples on the cluster for media alignment, input support, provenance, and overlap before reuse. Generated traces must not be marked `verified_explanation` solely because they come from a dataset release. Training on FakeVV would change its role from an unseen-dataset transfer benchmark to an in-domain benchmark; source videos must still remain separate across splits. This check does not change the selected training or evaluation datasets.
