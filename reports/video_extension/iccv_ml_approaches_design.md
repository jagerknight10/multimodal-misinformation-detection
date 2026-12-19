# DSVA study: learned video evidence for misinformation verification

The objective is a learned video processing model. DSVA and LoRA adapt Qwen2.5-VL to extract visual evidence and combine it with claims, OCR, transcripts, and external passages. The research question is whether DSVA improves predictions and transfer over ordinary video LoRA training under the same input and training conditions. This is a hypothesis, not a demonstrated result.

The current implementation supports Qwen2.5-VL only. The proposed submission target remains ICCV 2027, subject to experimental results. This study uses one DSVA architecture. See the [implementation guide](../../mmmisinfo/learning/README.md) and [review](learning_proposal_review_2026-12-18.md).

**Operation constraint**

Download dataset files and model weights only on the cluster. Run data preparation, real-backbone checks, and training there. Do not start training in the local workspace. Earlier engineering checks used synthetic frames and a small randomly initialised model; they do not measure research performance.

**Model**

1. Sample adjacent source-frame pairs across the raw video. Keep their actual timestamps and source indices. Use sparse cached frames for classification when needed, without inventing times or treating distant frames as adjacent.
2. A frozen Qwen visual encoder supplies native visual features. The forensic query bank receives visual features and valid local pixel residuals. Differences across distant sampled windows are disabled.
3. For the context query bank, obscure detected overlay patches before a separate frozen visual encoding. Preserve extracted OCR text as a separate assertion channel. Retain a feature-mask mode as a comparison. Overlay detection is heuristic and requires an annotation audit.
4. Add the two learned query summaries to the multimodal prompt. Native video tokens remain available by default. A comparison can omit them. This design does not guarantee that the complete verifier is independent of overlays.
5. Train LoRA in the language transformer. Predict deception mechanisms from the final prompt state. Condition the context frame-scoring head on that multimodal state, so different claims can produce different conflict scores for the same video.
6. Generate a verdict and supported explanation fields with one visual prefill and autoregressive decoding. Invalid generation remains invalid.

**Labels and losses**

Keep claim truth, visual provenance, and claim-media consistency separate. A truthful claim can accompany generated footage. Authentic footage can accompany a false claim. Audio manipulation does not become a positive visual target. A selected router check is not a confirmed finding.

Each mechanism label can be unknown. Use known annotations or calibrated, evidence-referenced teacher findings. Weight soft labels using a human-reviewed training sample. Keep the verdict and eligible explanation losses active when mechanism labels are unknown.

The objective is:

`L = L_verdict + L_explanation + lambda_attrib * L_mechanism + lambda_temp * L_temporal + lambda_orth * L_orth`

- `L_verdict` uses the dataset verdict.
- `L_explanation` uses independently verified explanations or eligible cited teacher explanations with calibrated reliability. Do not create filler rationales from the verdict.
- `L_mechanism` is a masked, reliability-weighted binary cross-entropy over known deception targets.
- `L_temporal` supervises each curve with its own known labels or applicable interval annotations. It never uses a false verdict alone to create a visual anomaly target.
- `L_orth` is an optional mean-vector cosine regularizer. It is off by default and does not prove disentanglement.

Synthetic splice augmentation is off by default. If enabled, it trains an auxiliary visual-localisation branch. The host verdict and verification rationale remain unchanged. Ordinary editing is not automatically misinformation.

**Evidence and split controls**

Freeze one evidence snapshot, filter it before teacher generation, and use that same snapshot for student training and controls. Apply known publication cutoffs without a future tolerance. Remove undated evidence when a cutoff is set. Mark evidence without a publication cutoff as retrospective. Page publication dates do not establish historical page contents.

Bind teacher targets to the actual claim, observations, and local media bytes. Reject stale supervision and old route-derived distillation exports. Use official split membership. Check source IDs, event IDs, content hashes, and approximate perceptual duplicate candidates across training, validation, and test sets. Do not delete legitimate paired-title examples merely because they share a source video inside one split.

**Experiment sequence on the cluster**

1. Audit accessible dataset releases and label meanings. Check positive and negative supervision coverage for each auxiliary task. Validate the importers against the actual release files.
2. Run the two-example GPU check. Confirm finite losses, gradients, checkpoint reload, generation, runtime, and peak memory. GPU capacity is not yet established.
3. Train an ordinary LoRA control and DSVA with identical frames, evidence, training examples, seeds, and decoding settings. Use `--lora-only` for the control.
4. Compare pixel masking, feature masking, and native-token availability. Audit whether overlay changes cause the targeted errors before claiming robustness benefits.
5. Evaluate on untouched in-domain and transfer sets. RAVM transfer requires provenance-label checks and imported-source de-duplication. FakeSV and POVFNDB require shared-source overlap checks.

Use full-cohort accuracy, Macro-F1, per-class scores, completion, grouped uncertainty, and measured compute. Score mechanisms only against independent known labels. Report sampled-window interval IoU as a diagnostic. GroundLie360 scene-transition F1 and POVFNDB key-element grounding are different tasks; their annotations must not be used as generic forensic anomaly masks.

**Literature position**

The [review](learning_proposal_review_2026-12-18.md) records the primary-paper checks. TRUST-VL already uses task-conditioned visual queries; Fact-R1 and AoTD establish related distillation methods; FakeSV-VLM studies detection and attribution adapters; FactGuard and 3MFact study evidence-based verification. Newer related work includes HyperClaim, CEVA, SIEVE, and SRM-FND. DSVA must demonstrate an additional benefit over these relevant controls. Cross-domain score drops alone do not prove that a shared projector causes interference.
