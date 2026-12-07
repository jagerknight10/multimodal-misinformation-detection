# Verification skill refinement

The runtime skills now use one common evidence contract across images and video.
These are refinements based on completed image experiments and video requirements.
They are not a new dataset-only induction. The earlier induction working files and
saved experiment responses remain the source record.

| Observed failure | Change |
|---|---|
| M4FC: a literal water-gun description becomes a claim about a real baptism | Keep only the claim's stated assertions; staging alone does not refute a literal scene description. |
| M4FC: generic visual plausibility is used to confirm an exact event | Separate visual compatibility from event, date, place, and media-origin verification. |
| M4FC: visible tweets or leaflets are treated as corroboration | Distinguish content in a post from independent evidence. |
| M4FC: empty evidence is turned into a fixed true or false decision | Remove both shortcuts. Keep evidence sufficiency explicit. |
| MMFakeBench: every case reaches cross-modal checks | Require a specific question per selected check. Permit an empty route with an unresolved question. |
| MMFakeBench: related events or later actions are treated as contradictions | Match the exact event and retain time order and source scope. |
| MMFakeBench: visual style replaces evidence of alteration | Require a specific cue and inspect competing capture or compression explanations. |

The M4FC counterfactual that forced true on empty evidence reduced accuracy from
72.9% to 57.1% on the completed 70-case run. That result rejects a general empty-
evidence override. It does not determine how a fixed model will perform after this
refinement. No new accuracy gain is claimed from changing the text.

The unified runtime text no longer includes example IDs, distortion-category
precedence, or a fixed binary fallback. Detailed reasoning traces are replaced by
short assertion findings with observation references. The router chooses checks
and tool requests; it does not supply a verdict. Existing image specialists retain
their identifiers. The video runner executes the unified skill after routing.

The old benchmark adapters retain their task-specific output categories. Their
prompt hashes now change with the refined skills; new runs need new output folders.

Evidence: [M4FC review](../../results/m4fc_pilot_50/qwen3-vl_32b/no_evidence_override_analysis.md),
[MMFakeBench review](../../results/serper_skill_scaling/routing_refinement_24_v2/qualitative_review.md),
[routing diagnosis](../../results/serper_skill_scaling/analysis/routing_bias_diagnosis.md).
