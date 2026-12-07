# Why routed predictions overuse the cross-modal class

## Main finding

The strongest problem is the route policy, followed by class aggregation. In the
original Qwen3-VL-32B run, the router selected `Check_cross_modal_consistency` on
**all 1,000 parsed samples**. It selected all three specialists on **734 samples**.
This is not selective routing: cross-modal is always active, while the other two
specialists are added or omitted.

The class output shows the same bias. The model predicted cross-modal on **453 of
1,000** samples, while the ground-truth class was cross-modal on **311**. Of the 453
cross-modal predictions, **185** were correct and **268** were false positives. The
false positives were 141 textual, 68 Real, and 59 visual samples. Cross-modal
precision was **40.8%** and recall was **59.5%**. The model both overused the class
and missed many true cross-modal cases.

| Ground-truth class | Correct predictions | Predicted cross-modal |
|---|---:|---:|
| Real | 219/300 | 68/300 |
| Textual | 129/300 | 141/300 |
| Visual | 38/100 | 59/100 |
| Cross-modal | 185/311 | 185/311 |

The entries in the last column show that cross-modal absorbs **47% of textual** and
**59% of visual** cases. The model does not only confuse closely related cases. It
also calls some Real samples cross-modal.

## Why the router sends every sample to cross-modal

The original route rules made cross-modal an easy default:

1. The rule selected cross-modal whenever the question concerned whether an image
   depicted the captioned person, event, interaction, place, or context. Every input
   in this benchmark has an image and caption, so that rule applied broadly.
2. The router said to select multiple specialists when a task combined textual
   factuality, visual integrity, and image-text pairing. The benchmark task can be
   described in exactly those terms.
3. For ambiguous tasks, it explicitly added cross-modal to another specialist.
   The evidence fields are present for nearly every item, so ambiguity did not remove
   cross-modal from the route.

The model results show a strong interaction between this wording and model behavior.
With the same original prompt, Qwen3.5:9B selected cross-modal on **58.1%** of parsed
outputs. Qwen3-VL-32B selected it on **100%**. This does not prove that model size
caused the difference because the model families also differ. It does show that file
length alone cannot explain the routing pattern.

## Why the cross-modal class wins during aggregation

- **The categories overlap, but the prompt lacks a strict primary-cause test.** A
  false caption can also be paired with an illustrative or manipulated image. The
  model often reports both findings, then promotes the image-caption relation.
- **Cross-modal checks are easy to trigger.** Any uncertainty about identity, event,
  setting, action, source, or image provenance can become a claimed mismatch. The
  model often treats “not confirmed” as “contradicted.”
- **The original cross-modal skill contained several Fake-directed rules for missing
  identifiers, empty evidence, and event-instance ambiguity.** These rules converted
  weak or absent evidence into cross-modal suspicion. The revised skill removes these
  shortcuts, but the targeted pilot shows the model still makes similar inferences.
- **The router and specialists see the same full prompt in one call.** A reported
  route does not prevent the model from using an unselected specialist's reasoning.
  The same response also chooses the final class, so the route and aggregation are
  not independent stages.
- **Evidence relevance can be weak.** Caption-only search can return a different
  event with similar terms. For `serper-78`, the evidence referred to the Karen Read
  verdict in Dedham, while the caption concerned a different verdict in Sanford. The
  model used that result to call a Real item textual distortion. This is a retrieval
  relevance failure, not evidence that the caption is false.

## What worked in the revised pilot

The targeted 24-case pilot re-ran previous cross-modal errors. The new route and
aggregator corrected **9/24** four-way classes and **15/24** binary judgements. The
previous routed output was correct on **0/24** by design, because all cases were
selected from its errors. The baseline was correct on **14/24** four-way labels and
**17/24** binary labels, so the revised routed prompt still did not beat the baseline
on this subset.

- **Relevant evidence can anchor a textual decision.** For `serper-301`, evidence
  states that Peking University is in Beijing, while the caption says Thailand. The
  revised output assigns textual distortion. The factual contradiction is specific
  and does not depend on the image.
- **Supported text plus an inconclusive image can remain Real.** For `serper-171`,
  evidence supports the Taser incident. The image shows a Taser but does not identify
  the incident. The revised output treats the image check as insufficient and returns
  Real. This is the right distinction between lack of image provenance and mismatch.
- **Clear manipulation can select visual distortion.** For `serper-690`, the image
  depicts an impossible explosion from a person's head. The revised route selects the
  visual specialist and assigns visual distortion.

These successes share a clear, independent signal: a specific textual contradiction,
relevant evidence, or visible manipulation cue. The revised aggregator works best
when the primary cause is directly established.

## Why Real and visual cases still fail

### Real cases

- **Caption meaning is narrowed without support.** In `serper-233`, the caption says
  “riding down the beach.” The image shows people riding horses. The model assumes
  “riding” means bikes or surfboards and calls it a mismatch. The caption also allows
  horseback riding.
- **Missing temporal action becomes contradiction.** In `serper-272`, the image
  shows two snails at different positions on a wall. The model says the image does not
  show one snail “trying to keep up.” A still image cannot prove that action or intent;
  this finding should be insufficient.
- **Purpose is inferred from pixels.** In `serper-270`, the caption says an official
  posted a photo to show government action. The image cannot establish why the photo
  was posted. The model treats the missing purpose cue as a mismatch.
- **A truncated caption causes a false visual claim.** In `serper-276`, the text says
  “missing yearold.” The image shows an older woman. The model reads the text as a
  missing child and calls a mismatch. The benchmark label is Real. The caption likely
  lost an age value, so the model should preserve uncertainty instead of inventing an
  age.

These errors come from semantic overreach. Shortening the skill does not fix them by
itself. The route and aggregator must require an explicit conflict between a stated
claim and an observed image detail.

### Visual cases

Of 100 visual ground-truth samples in the 32B run, only 38 were classified visual;
59 were classified cross-modal. The revised pilot shows two routes to this error:

- **The router can omit visual review.** For `serper-607` and `serper-636`, the images
  visibly combine or transform content, but the revised route selects only
  cross-modal. The captions are vague, so the model then treats the image-caption
  relation as the problem instead of checking whether the image itself is edited.
- **The aggregator can demote manipulation.** For `serper-601`, both visual and
  cross-modal checks are selected, but the final class is cross-modal. A cat in a
  destroyed city is a manipulated or generated image; the caption “there's a new guy
  in town” is vague and does not establish a literal mismatch. The visual finding
  should take priority.

The model selects visual more reliably when the manipulation cue is unmistakable,
such as the impossible head explosion in `serper-690` or the impossible runway scene
in `serper-667`. Subtle edits and surreal composites are more often treated as
caption mismatch. This points to a weak visual trigger and a weak primary-cause rule.

## Interpretation

The evidence does **not** support a simple “cross-modal skill is too long” diagnosis.
The original skill was much longer than the other specialists, but the route wording
also made cross-modal applicable to nearly every sample. After the skill was shortened
and the route rules were tightened, the revised model still selected cross-modal for
22/24 targeted cases and predicted it for 10/24. The changes were made together, so
this pilot cannot isolate the effect of length. It does show that length reduction
alone is not a sufficient fix.

The main causal chain is:

**broad route trigger → cross-modal check is almost always active → uncertain or
ambiguous image-caption relation is described as a mismatch → cross-modal label wins
over textual or visual findings.**

## Second revision on the same 24 cases

Revision 2 added a visual screen for every image and required more specific evidence
from each specialist. On the same cases, exact-class accuracy changed from 9/24 to
10/24, binary accuracy from 15/24 to 16/24, and cross-modal predictions from 10/24 to
5/24. Visual-class accuracy increased from 2/8 to 7/8. Textual-class accuracy fell
from 6/8 to 2/8, while Real-class accuracy remained 1/8.

The visual screen helped on images with clear edit or synthesis cues. It also shifted
some textual cases to visual because the image appeared synthetic. In several of
those cases, the benchmark's primary class is textual. The aggregator therefore needs
to distinguish an independently false textual claim from a secondary synthetic
illustration. Revision 2 did not fix the Real cases: ambiguity, wrong-event search
results, and unsupported temporal or motive inferences remain.

The route itself remains non-selective. Revision 2 still selected the cross-modal
specialist on all 24 cases. It reduced cross-modal final labels through aggregation,
not through selective routing. This is a targeted subset and not a full-benchmark
estimate. The case-level comparison is in
`results/serper_skill_scaling/routing_refinement_24_v2/qualitative_review.md`.

## Design implications

1. Route cross-modal only when the caption makes a specific, literal, visually
   checkable claim and the image contains a candidate conflicting detail. A caption
   and image being present is not enough.
2. Route visual review when there are visible cues of editing, synthesis, or
   compositing, even when the caption does not ask whether the image is manipulated.
   Routing selects a check; the visual specialist confirms the finding.
3. Require each contradiction to name the exact caption claim and the exact conflicting
   evidence. If either side is missing, use `insufficient`.
4. Do not infer unstated details, infer intent from an image, or treat an action absent
   from a still image as a contradiction.
5. For the primary class, prefer a directly established textual or visual distortion
   over a speculative cross-modal mismatch. Use cross-modal only when a positive,
   image-specific conflict remains after this check.
6. Keep the one-call design if desired, but require an ordered route, specialist
   findings, and aggregation. A later two-call comparison could test whether hard
   separation improves compliance; the current results do not show that two calls are
   required.

## Sources in this repository

- Full-run metrics and route counts: `results/serper_skill_scaling/analysis/metrics.json`
- Full-run analysis: `results/serper_skill_scaling/analysis/analysis.md`
- Raw full-run responses: `results/serper_skill_scaling/qwen3_vl_32b/routed.jsonl`
- Revised 24-case outputs and prior-condition comparisons:
  `results/serper_skill_scaling/routing_refinement_24/`
- Case-by-case pilot review:
  `results/serper_skill_scaling/routing_refinement_24/qualitative_review.md`
