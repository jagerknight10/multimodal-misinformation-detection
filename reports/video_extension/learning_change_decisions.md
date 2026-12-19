# DSVA implementation record

Status: the user authorised implementation of the review fixes. Dataset downloads, preparation, real-backbone checks, and training must run on the cluster. Do not run further training tests locally.

Objective: a learned video processing model based on DSVA. D-SEGN and alternative architectures are outside the current scope.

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
