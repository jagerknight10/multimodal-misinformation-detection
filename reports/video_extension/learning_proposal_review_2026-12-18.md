# Learning extension review - 18 December 2026

Follow-up: implementation was authorised after this review. See the [implementation record](learning_change_decisions.md) for fixes and remaining cluster validation. The findings below describe the reviewed version.

**Decision: revise, then run a small pilot.** The problem is useful and the DSVA code is a working small-model prototype. The proposal is not yet ready for the full experiment plan. Its main risks are incorrect supervision, an unproved separation of visual information, and a scope that combines several research projects.

This review covers `iccv_ml_approaches_design.md`, the video experiment reports, all modules in `mmmisinfo/learning/`, the new data importers, the preparation and evidence paths, and the Slurm scripts. The literature search covers directly relevant work available by 18 December 2026. It is a targeted review, not an exhaustive systematic survey. Method and table checks are deeper for VMD-FACT, Fact-R1, FactGuard, TRUST-VL, FakeSV-VLM, POVFNDB, and GroundLie360. Some newer papers were checked for contribution overlap through their method sections or official abstracts; their results were not reproduced.

**What is sound**

- Claim truth, media manipulation, and a false claim-media pairing require different evidence. A single similarity score cannot resolve all three.
- Preserving OCR as a separate input is useful. Removing an overlay from scene features must not remove its text from verification.
- A frozen evidence snapshot is a good basis for controlled comparisons.
- Testing transfer between social video, broadcast titles, and generated video is valuable if the source events, videos, and evidence remain separate across splits.
- A frozen base model with LoRA and small visual adapters is a reasonable pilot design. The default DSVA adapter has 26,584,066 parameters, excluding LoRA and the attribution head. The proposal's approximate 30M adapter estimate is reasonable.

The statement that one visual projector *causes catastrophic interference* is a hypothesis. Existing cross-dataset results do not establish that cause. Changes in language, class balance, event overlap, training data, and retrieval can also cause a performance drop. Mean-vector orthogonality does not prove that two streams contain separate causal factors.

**Literature checks and effects on the proposal**

| Work | What it establishes | Effect on this proposal |
|---|---|---|
| [VMD-FACT, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_VMD-FACT_A_New_Video_Dataset_and_MLLM-based_method_for_Detecting_CVPR_2026_paper.pdf) | RAVM includes generation from authentic claims as well as manipulated claims. Its IEEG method distills evidence-graph reasoning. | A true claim can accompany generated pixels. Separate pixel provenance from the veracity label. The paper does not clearly identify the IEEG backbone as Qwen2.5-VL, so “exact backbone parity” is not established. |
| [Fact-R1, NeurIPS 2025](https://arxiv.org/html/2505.16836v3) | Uses reasoning SFT, DPO, GRPO, and OCR/caption auxiliary tasks, with fake-entity checks. | Structured reasoning targets, teacher filtering, entity grounding, and OCR supervision are prior work. Specify the additional benefit of DSVA. |
| [FactGuard, ICML 2026](https://proceedings.mlr.press/v306/li26ip.html) | Learns tool use and evidence refinement. Published Table 7 gives the cross-dataset FakeVV results used in the proposal. | The 81.2 to 65.4 and 83.0 to 72.7 accuracy comparisons are supported. Cite Table 7, not Table 1. They show a domain gap, not its architectural cause. |
| [TRUST-VL, EMNLP 2025](https://arxiv.org/html/2509.04448) | QAVA uses learnable question-conditioned tokens, self-attention, and visual cross-attention, alongside a general visual path. | Calling this only an entangled monolithic stream hides a close architectural predecessor. Compare against a temporal QAVA-style adapter. |
| [FakeSV-VLM, 2025 preprint](https://arxiv.org/html/2508.19639) | Uses artifact tokens, detection and attribution MoE modules, and alignment-based event checking. | Detection plus mechanism attribution is already studied. Its lack of open-web retrieval is a boundary, not proof that it fails on RAVM or FakeVV. |
| [POVFNDB / POVFND-CoT, ACL 2026](https://aclanthology.org/2026.acl-long.2103/) | Distinguishes creator-added content from shooting footage and evaluates perception, grounding, and reasoning. | Supports the problem choice. Key-element time ranges are evidence locations, not ground-truth manipulation intervals. Do not use them as forensic anomaly masks. |
| [GroundLie360 / FakeMark, ACM MM 2025](https://arxiv.org/html/2509.08008) | Provides misinformation types and text, temporal, and spatial grounding. | The 2.37% temporal-edit grounding F1 is correct. Temporal-edit grounding uses scene-transition decisions; CGI also has spatial-temporal IoU. A custom interval IoU cannot be compared directly with every official score. |
| [3MFact / TRUE, AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/35048) | Uses multiple roles and iterative internal/external evidence verification. | Move it out of a blanket category of closed-world adapters. It is an evidence-based verification predecessor. |
| [AoTD, CVPR 2025](https://arxiv.org/html/2412.01694) | Distills verified outputs of specialist video tools into a video model for VideoQA. | Supports feasibility, but teacher-to-student specialist distillation alone is not new. This is a general VideoQA method, not a misinformation benchmark result. |
| [The Coherence Trap / AMD, CVPR 2026](https://arxiv.org/html/2505.17476) | Studies aligned deceptive image-text content with artifact-aware reasoning. | Include as related image-level work. Semantic alignment does not establish factual correctness. |
| [HyperClaim, July 2026 preprint](https://arxiv.org/html/2607.28375) | Learns heterogeneous temporal hypergraph reasoning over text and frames, with a discrepancy readout and cached-feature training. | A close comparison for D-SEGN. An actual trainable graph alone is not a sufficient novelty claim. |
| [CEVA, November 2026 preprint](https://arxiv.org/html/2611.22141) | Organizes frames into aligned and complementary evidence roles before fusion, with controlled frame-selection comparisons. | A close comparison for evidence separation and frame selection. Keep the frame pool and budget fixed. |
| [SIEVE, version updated 9 December 2026](https://arxiv.org/html/2607.18080) | Separates evidence acquisition from verification through OCR, ASR, and visual channels; tests FakeTT-to-FakeVV transfer. | Include in transfer and efficiency comparisons. Its restriction to within-video evidence leaves a distinct role for external verification. |
| [SRM-FND, ACM MM 2026](https://arxiv.org/html/2608.26787) | Combines improved teacher reasoning, topic-adaptive tuning, and cross-sample review. | A relevant training and transfer comparison. Distinguish architectural gains from improved teacher data. |
| [MisVideoQA / MisAgent, ACL 2026](https://aclanthology.org/2026.acl-long.1716/), [CSI, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1274/), and [cognitive-bias evaluation, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.616/) | Study process explanations, collaborative external-evidence verification, and susceptibility to social cues. | Add to the related-work map. Explanations, specialist roles, and evidence integration are established directions. |

VMD-FACT needs careful wording. Tables 3 and 4 use **VideoLLaMA2-7B**, not IEEG. The paper's IEEG transfer gap therefore remains a valid observation. The reported RAVM-to-FakeTT Real F1 of 26.23 is below FakeTT-trained Real F1 of 59.48, but above the zero-shot value of 21.60. The RAVM-trained Macro-F1 is 56.74 versus 56.63 for FakeTT training. State both gains and losses. These results do not support a general claim that all RAVM training collapses transfer.

**High-priority findings in the design and code**

1. **Pixel authenticity is inferred from claim truth.** `teacher_distill.py:28` returns authentic pixels for every real example. `video/data.py:328` does the same for RAVM. This conflicts with RAVM's generated videos for authentic claims. Store separate, possibly unknown labels for claim truth, visual synthesis/editing, audio manipulation, and claim-media consistency. A missing label must not become a negative label. The attribution targets for deception can remain separate from a media-provenance auxiliary task.

2. **The temporal loss can reward false visual alarms.** `dsva_adapter.py:318` selects the maximum visual/context curve when a fake example has only a textual mechanism. It then applies a positive video-level MIL target. A local probe with the default loss weights produced a forensic-logit gradient of `-0.05` for authentic video with a false text claim. An optimizer step would increase the false visual anomaly. Apply each temporal loss only where that mechanism and annotation are known. Text-only false claims need no positive visual-localization target.

3. **Router choices are used as confirmed mechanism labels.** `teacher_distill.py:45` and `:54` use selected checks as positive mechanisms. A router requests a check before that check establishes a defect. Unknown fake social videos also default to cross-modal manipulation with authentic pixels at `:65`. These are assumptions, not ground truth. Use verified findings with source references, retain label confidence, and mask unknown targets during loss and evaluation. Verdict agreement alone does not validate a rationale or an entity claim.

4. **The overlay path is not shown to remove overlay information.** Masking happens after the frozen visual encoder, which can mix information across patches. The original unmasked visual tokens also reach the LLM (`dsva_qwen_vl.py:341`). In a tiny-model pixel intervention, changing only the masked image region changed unmasked visual features and the context output. The existing test changes features after encoding, so it misses this route. Compare feature masking with a separate encoding of obscured overlay pixels and test the contribution of the original visual path. Treat “deconfounded” as an objective until interventions support it.

5. **Temporal evidence is too weak for the stated flicker claim.** `dataset.py:115` prefers cached frames over raw video and pads shortages by repeating the final frame. It can assign estimated times when times are unknown. Sixteen uniform frames from a long clip are not adjacent-frame forensic evidence. Use short windows of adjacent decoded frames for residuals, keep global scene sampling separate, and carry exact source timestamps into masks and evaluation. Do not publish precise localization scores from estimated release-frame times.

6. **Evidence filtering does not establish a leak-free experiment.** `leak_filter.py:125` permits a 24-hour future window and keeps undated sources by default. The strict-undated option is not applied to inline evidence. The supplied teacher script reads unfiltered frozen evidence, while the student dataset later filters it; target reasons can therefore retain removed evidence. Filter before teacher generation and supply that same snapshot to all conditions. Distinguish retrospective web verification from publication-time verification. A page's old publication date does not prove its current text existed at the cutoff. A domain blocklist also does not remove syndicated answer leakage.

7. **A split request can silently include unsplit records.** `video/data.py:311` filters only when the row already has a split. A probe loaded the same unsplit row with both `split='train'` and `split='test'`. Reject a split request without a verified membership map. The current de-duplication checks exact normalized claim hashes and source IDs, not video-content hashes or near-duplicate footage. `merge-manifests` removes duplicate sample IDs only. Add source/event overlap reports and perceptual duplicate checks before any transfer claim.

8. **Invalid generation becomes a class decision.** `dsva_qwen_vl.py:93` uses attribution thresholds or a real fallback when a valid verdict is missing. An empty response with low attribution probabilities returned `real`. Keep invalid/abstain outcomes explicit and report coverage and full-cohort accuracy. If an attribution classifier is a planned fallback, define and evaluate it as a separate decision policy. Valid JSON alone is not a valid output schema.

9. **The dependency range includes an unsupported version.** Tests passed with Transformers 5.15.0. The allowed minimum, 4.49.0, has no `get_video_features` method in the [official source](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py), but the wrapper requires it at `dsva_qwen_vl.py:335`. Pin a tested environment or implement and test the older path. The loader also explicitly loads Qwen2.5-VL; the proposed Qwen3-VL backbone needs its own integration.

**Other changes needed before scaling**

- The context time head sees video features, not the claim or evidence. It can estimate visual salience, but cannot identify which interval conflicts with different claims about the same video. Add claim-conditioned localization after multimodal reasoning, or restrict the claim made for that output.
- Screen-coordinate persistence is only a heuristic for overlay detection. Static scene signs can persist; animated overlays can move. Camera-motion compensation, shot boundaries, and a small human mask audit are needed. The standard preparation path returns OCR text, not the proposed region detector's boxes. Box indices must follow any frame resampling.
- Random donor splices do not always make a truthful report false. Normal news includes cuts and B-roll. Use synthetic splices for an auxiliary edit-localization task unless the changed claim-media relation is verified. The current augmentation also retains the host's transcript/OCR after replacing frames.
- For RAVM, audio-only manipulation maps to the visual-forensic target while pixels remain marked authentic. A probe confirmed this combination. ASR text cannot expose all acoustic manipulations. Add a separate audio task or state and evaluate the visual/text scope.
- The GroundLie360 importer expects JSON/JSONL with seconds. The [official release](https://github.com/yangbingjian/GroundLie360/tree/main/dataset) supplies CSV annotations and frame-index alignment instructions. Validate a real release row and its frame-to-time conversion. The tests use invented fixtures, so release compatibility is not established.
- The trainer's final partial accumulation update does not use GradScaler when fp16 is active and does not correct partial-batch scaling (`train_dsva.py:310`). It also saves adapter weights without optimizer, scheduler, and RNG state for exact resumption. These are separate fixes from research validity.
- D-SEGN is a specification, not implemented code in this checkout. The one-GPU runtime and memory estimates have no measured 7B training profile. Generation has one visual prefill followed by autoregressive decoding; describe this as one verification run rather than one total forward pass.

**Assessment of the current evidence**

The [976-example report](fakevv_first1000_results.md) records routed accuracy of 79.10% versus 77.46% for the evidence-assisted baseline: 16 additional correct examples. On the valid paired subset, the reported advantage is 9 examples. These are useful observations, but their uncertainty and source-video dependence are unknown. The report was transcribed from cluster output; the raw paired predictions were not available locally for this review.

These results do not test trained DSVA. The native baseline has 248 failures and different evidence access, so its 51.54% score cannot identify a skill or architecture benefit. Keep the second FakeVV cohort untouched by method selection. Compute paired uncertainty by source video, and by event where feasible, when the raw outputs are available.

**Recommended scope**

Use **one DSVA-based study**, with footage/overlay separation as the first question. Defer D-SEGN and the full forensic benchmark suite. A useful primary hypothesis is:

> Explicit separation of scene evidence and on-screen assertions improves verification under overlay changes and transfer to another video domain, with the same evidence, frame budget, and training data.

Keep the forensic stream as a later, separately supervised extension. Do not require all truthful videos to have authentic pixels. Do not require every false example to contain a local visual anomaly.

Start with one accessible training dataset, preferably FakeTT if access is already approved. Use FakeVV for held-out transfer, and use a small training-only annotation set to validate mechanisms and masks. If RAVM is used first, complete a provenance-label audit before training. FakeSV/POVFNDB require overlap checks because POVFNDB is built from FakeSV. Dataset access, cluster GPU memory, and usable annotation counts remain practical unknowns.

**Smallest useful experiment**

1. Audit actual training, validation, and test files. Verify label meanings, split membership, source/event overlap, usable media, timestamps, and retrieval policy. Separate unknown, silver, and human labels.
2. Correct the high-priority paths above. Run one real-backbone forward/backward/generation check, a short overfit check, and a memory/time profile. Use this to choose the GPU job size.
3. Compare the frozen model, ordinary LoRA SFT, a capacity-matched single-bank adapter, and the two-bank model. Hold the teacher examples, textual inputs, resolution, frames, evidence, and decoding limits fixed.
4. Add controls for no mask, an equal-area random mask, and audited overlay masks. Measure whether changes come from masking, extra capacity, teacher data, or evidence access. Add orthogonality only as an ablation.
5. Use paired overlay changes that preserve the claim and physical event, plus claim swaps with verified relation labels. Preserve legitimate OCR evidence. Include normal cuts, compression, and generated-but-truthful videos as controls for any forensic branch.
6. Report in-domain and untouched-target Macro-F1, per-class scores, invalid-output rate, source-group confidence intervals, and measured cost. Score mechanisms only on independently labelled examples. Use each dataset's official grounding protocol.

Proceed to a larger run only if the two-bank model adds a stable benefit over ordinary SFT and the matched-capacity adapter, reduces the targeted overlay errors, and preserves useful OCR and target-domain performance. A positive aggregate score with no effect on the proposed failure mechanism would not validate the explanation.

**Checks performed**

`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest -q mmmisinfo/learning/test_learning.py` completed with **8 passed in 7.44 seconds**. The tests cover small-model training, gradients, checkpoint reload, generation, and synthetic preparation. Additional local probes confirmed the loss conflict, parser fallback, cutoff behavior, audio mapping, missing-split overlap, and post-encoder overlay information path. No 7B model weights were downloaded, no cluster run was launched, and no new benchmark performance was measured.

The original proposal and implementation were left unchanged. This file records the review and the proposed validation work.
