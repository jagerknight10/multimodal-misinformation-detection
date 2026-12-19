Follow-up changes were implemented after this review. See [the change record](learning_change_decisions.md) for the fixes and remaining cluster checks. The findings below describe the reviewed state.

**DSVA revised implementation review**

19 December 2026. Reviewed the working-tree changes against commit `c1ed2c9`, including the three new learning modules/tests and five Slurm scripts. Unrelated workspace changes were outside this review.

**Assessment**

Fix the P1 findings before a full training run. The code includes claim-conditioned queries, separate visual-evidence targets and an earlier classification boundary. Several connections needed for the proposed behavior are still missing.

This was a review only. The source code and training plan were not changed.

**1. P1. The temporal selector cannot change the frames used for a prediction.**

The [dataset](../../mmmisinfo/learning/dataset.py#L337) decodes frames before the selector runs. It uses `record.selected_anchor_indices` if present and otherwise uses uniform anchors. No code writes the learned selection back into that field. In the [model](../../mmmisinfo/learning/dsva_qwen_vl.py#L460), only `sel_out.st_gates` reaches DSVA. The selected scan indices never gather visual features or trigger decoding.

The [gates](../../mmmisinfo/learning/temporal_selector.py#L144) equal one in every forward pass. Changing selector scores can therefore change its reported selection while leaving the visual inputs and prediction unchanged. The backward pass associates those selected scan scores with unrelated uniformly decoded windows. A nonzero gradient does not establish that the selector learns the proposed selection task.

A control-flow probe with mocked projections changed selected indices from [8,9,10,11] to [0,1,2,3] and obtained identical all-one forward gates. No model was created or trained.

Fix the data flow so selected indices choose the corresponding source windows or cached candidate features before verification. Bind any differentiable surrogate to those same candidates. Add a cluster test that changes selector scores and checks decoded source indices, timestamps, masks and actual verifier inputs. Require scan caches when selection is enabled.

**2. P1. The default visual-evidence head still sees unmasked banner pixels.**

The [collator](../../mmmisinfo/learning/dataset.py#L494) puts native video placeholders before `<|vis_status|>`. The [model](../../mmmisinfo/learning/dsva_qwen_vl.py#L420) fills them with original, unmasked visual features. Causal attention excludes later OCR, audio and search, but it permits this earlier unmasked route. The [training job](../../scripts/slurm/02_train_dsva_gpu.sbatch#L28) retains native video tokens.

The new [leakage test](../../mmmisinfo/learning/test_v2_components.py#L181) disables native tokens and changes only later text. It does not cover the default configuration or changed banner pixels. A pure prompt-assembly probe confirmed that native video IDs occur before the visual-status boundary.

Use clean visual tokens before the boundary. Put any original-view tokens needed for the final verdict after it, or disable them for that path. Test a pixel intervention under the actual Slurm defaults.

**3. P1. Unsupported claims still receive a positive temporal-conflict target.**

The [temporal loss](../../mmmisinfo/learning/dsva_adapter.py#L350) uses `mechanism_targets[...,2]` as the context-window target. The [GroundLie360 importer](../../mmmisinfo/video/data.py#L429) sets that target for both contradictory and unsupported content. FakeVV fake rows also receive a positive cross-modal target. With no interval mask, the loss pushes the highest-scoring windows upward.

The new separate visual-evidence labels do not prevent this older loss from running. The Slurm job retains `lambda_temp=0.3`. Generic B-roll paired with an unsupported claim can therefore be trained to contain a localized conflict, although no frame establishes one.

Retain these examples for verdict learning and the appropriate visual-evidence objective. Apply a temporal-conflict objective only when the available annotation supports that interpretation. Missing visual evidence needs its own supervision. Do not create a positive interval from the combined cross-modal flag.

**4. P1. Scan preparation succeeds even when every scan fails.**

The [scan CLI](../../mmmisinfo/learning/__main__.py#L300) catches every per-video exception, discards its message and writes rows without caches. It then exits successfully. A mocked invocation with an OCR error returned exit code zero, `scanned=0` and `failed=1`.

The [dataset](../../mmmisinfo/learning/dataset.py#L333) accepts missing caches, and the [model](../../mmmisinfo/learning/dsva_qwen_vl.py#L450) silently skips selection without features. The result can be a full training run with a configured but unused selector. OCR dependencies are also absent from the learning extra in `pyproject.toml`.

Record each failure and its cause. Fail the selected training workflow if required caches are missing or invalid. Document and pin a supported OCR backend. A deliberate fallback should be an explicit experiment setting.

**5. P2. OCR boxes are not tracked to the frames consumed by DSVA.**

The [alignment](../../mmmisinfo/learning/dataset.py#L265) accepts boxes only within about half a source-frame interval of the selected timestamp. With the current different scan and uniform sampling schedules, most scan boxes can disappear. Even when a box matches the first frame of a pair, there is no tracking to another view.

A metadata-only probe supplied a box at 1.0 seconds and a 30 fps pair at 1.1 and 1.133 seconds. Alignment dropped the box. If any other boxes match, the dataset enters the box-based path, leaving other windows without fallback masks.

There is a second timing issue when the [scan builder](../../mmmisinfo/learning/temporal_selector.py#L239) receives existing OCR boxes. It interprets their frame-list index as a scan-list index without remapping source timestamps.

Carry source-frame identity through both paths. Propagate boxes using a tested tracker or run OCR at the actual selected anchors. Test moving scene text and static overlays across selection changes.

**6. P2. Evidence dropout retains explanations that cite removed evidence.**

The [dataset](../../mmmisinfo/learning/dataset.py#L389) randomly omits audio and search. It retains the original [target and explanation weight](../../mmmisinfo/learning/dataset.py#L431). The training job sets this probability to 0.4.

A text-only probe removed passage [s1-p1] from the prompt while the independently verified explanation target still cited it. This rewards a generated reference without its supporting observation. For visually insufficient examples, removing the only useful context also makes verdict supervision encourage reliance on dataset correlations.

Suppress or rebuild explanation targets when their evidence is removed. Apply modality dropout where the remaining observations support the target, or limit it to the auxiliary visual objective. Preserve the full-evidence verdict path for the B-roll example.

**7. P2. The null score uses different training and inference probabilities.**

The [null loss](../../mmmisinfo/learning/dsva_qwen_vl.py#L623) trains `sigmoid(null_logit)` as a binary probability. The [selector](../../mmmisinfo/learning/temporal_selector.py#L132) exports a softmax over the null token and all scan frames. These are different quantities. With 300 frame logits and a null logit all equal to 10, the training probability is 0.99995 and the exported null probability is 0.00332.

The null output also never changes the selected windows or prompts further inspection. Use one probability definition in the objective, output and decision rule. Define whether it means evidence is missing from the observed sample or from the entire clip. Evaluate it against that definition.

**8. P2. The banner classifier trains on a different kind of box from production OCR.**

The [training command](../../mmmisinfo/learning/__main__.py#L248) uses full banner rectangles as positives and invented narrow moving boxes as negatives. The negative boxes need not contain any text in the video. The [features](../../mmmisinfo/learning/banner_detector.py#L70) directly expose width, height, persistence and motion. This permits a trivial size rule.

Production OCR supplies word or line boxes rather than the full colored banner rectangle. A model can fit the synthetic training examples while treating real banner text as scene text. The reported training accuracy on those same boxes cannot validate this boundary.

Run the chosen OCR engine on rendered training clips and label its detections using the known synthetic overlay mask. Add actual scene-text detections, including stationary signs, and moving overlays. Evaluate on a separate audited set with the same sampling schedule used at inference. Train this detector on training sources only. The scan Slurm script currently trains it on whichever manifest is passed if its checkpoint is missing.

**9. P2. The banner-consistency branch removes the distractor before testing it.**

The [augmentation](../../mmmisinfo/learning/dataset.py#L442) renders a banner and immediately replaces its known region with grey. The [paired loss](../../mmmisinfo/learning/dsva_qwen_vl.py#L655) compares only DSVA summaries of the extra-masked view against the original summary. It does not run a paired verdict or visual-head loss on the misleading overlay, nor supply the altered overlay text.

This currently trains consistency under an additional occlusion. Its random placement can hide decisive scene evidence while the target summary is held fixed. It cannot by itself establish resistance to misleading banner content.

Protect the evidence needed for the unchanged label, or label loss of evidence explicitly. Test the complete detector and verifier on matched clean, accurate-overlay and misleading-overlay inputs. Use a matching grey-mask control to identify the contribution of banner content.

**10. P2. New preprocessing inputs are not bound to caches and evaluation resumption.**

The [scan builder](../../mmmisinfo/learning/temporal_selector.py#L218) reuses any existing cache without checking video bytes, base-model revision, OCR settings, banner weights or scan settings. The payload stores none of those fingerprints.

The [evaluation fingerprint](../../mmmisinfo/learning/eval_dsva.py#L168) hashes source media and trainable model parameters, but not scan-cache bytes or banner-classifier weights. Changing either in place can change preprocessing while already saved predictions are reused. Training checkpoints also omit the detector from their preprocessing specification.

Bind the scan cache to all inputs that affect it. Save the detector identity and settings with the checkpoint. Include detector and scan hashes in training and evaluation identities. Reject incompatible resumption.

**Additional points**

- [Claim conditioning](../../mmmisinfo/learning/dsva_qwen_vl.py#L396) averages raw token embeddings before any language-transformer computation. That representation loses token order. Claims made from the same tokens in a different order can give the selector and adapter the same query. Use a contextual text representation if the claim includes roles or temporal order.
- With FakeVV alone, the new visual-unsupported head has no independent targets, and the contradiction head receives real negatives without fake positives. Report positive, negative and unknown coverage per dataset before making claims about these heads.
- The active Markdown proposal and learning README still describe the earlier architecture and setup. Update the handoff after fixing the implementation.

**Checks performed**

- Parsed 19 Python files with `ast.parse`.
- All five Slurm scripts passed `bash -n`.
- Seven selected tests passed. They cover label conversion, partial labels, calibration rules, evidence filtering, release-schema fixtures and invalid-output scoring. No selected test trained a model.
- Mocked probes confirmed the unused selector indices, the native-token route before the visual head, OCR timestamp loss, successful exit after total scan failure, the null-probability mismatch and explanations citing removed passages.
- `git diff --check` passed for the reviewed source changes.

No dataset or model weights were downloaded. No media was decoded or prepared. No model training, optimizer update or model backward pass was run. The full new test file was not executed because [one test trains the banner classifier for 60 epochs](../../mmmisinfo/learning/test_v2_components.py#L99), and other tests run model backward passes. Real-backbone behavior, GPU memory, runtime and research performance remain unverified.
