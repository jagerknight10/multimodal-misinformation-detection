---
name: mm-router
description: Select a small set of question-specific factuality, integrity, and claim-media checks, then hand off the available evidence without predicting the verdict.
---

# Route multimodal verification

Map open questions to checks. Use the literal `{claim}`, available `{media}`,
and `{sources}`. A route identifies work to do; it is not a specialist finding.

## R1. Form questions before selecting experts

1. Extract the material assertions. Note which depend on external facts, visual
   integrity, or the claimed relationship between text and media.
2. Perform one brief image screen: `cue_found`, `no_clear_cue`, or `uncertain`.
   Name a region or feature for `cue_found`; explain any visibility limitation.
3. Assign each distinct open question below. Consolidate duplicates, then stop
   route selection. Do not repeatedly reconsider the same plausible routes.

## R2. Match the question to an expert

| Question to resolve | Runtime expert | Handoff |
|---|---|---|
| Is a stated fact, quotation, date, quantity, or attribution supported by a relevant source? | `Check_textual_factuality` | Exact assertion, source passages, unresolved fact |
| Was a specific face, expression, sign, object, or frame materially changed or synthesized? | `Check_visual_manipulation` | Integrity assertion, candidate cue and region/time, original or provenance if supplied |
| Does this media depict the stated person, action, event, place, date, or sequence? | `Check_cross_modal_consistency` | Literal relationship, relevant visible elements, candidate image-origin evidence |

Select visual review for a named cue, a source describing a matching alteration,
or an explicit authenticity question. A low-resolution image alone is not a cue.
An uncertain screen with no specific integrity question can remain unresolved.

Select cross-modal review for a concrete relationship to test, even when it may
prove consistent. The mere presence of caption and image is not a routing reason.
Select textual review for an external factual question, not to repeat every media
relationship already assigned to cross-modal review.

## R3. Handle combined and unavailable checks

1. Select multiple experts only when they answer distinct material questions.
   A changed sign with a factual attribution can need visual and textual checks;
   proving image origin can need a relationship check alongside claim verification.
2. If sources are missing, request a targeted search only when permitted. Give
   the expert an unresolved question if retrieval is unavailable. Do not replace
   external factual verification with a generic visual comparison.
3. For video, attach the relevant interval or transcript span. Request closer
   frames, OCR, or ASR only for a question that the available tool can answer.
   These are extensions of the evidence contract, not learned video specialists.

An empty route is valid when no specific available check can address the remaining
question. All three experts are valid when three distinct questions justify them;
there is no quota and no preferred verdict or distortion class.

## R4. Hand off once

Return selected runtime identifiers, one question per expert, relevant source or
media references, and unresolved questions or permitted tool requests. Keep each
reason to one sentence and use the caller's schema. Pass the original claim
without rewriting it. Do not include provisional answers, a final verdict, or
repeated evidence. The executor returns findings; the aggregator decides.

For routing examples and source limitations, read
[references/routines.md](references/routines.md) when needed.
