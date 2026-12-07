---
name: mm-unified
description: Apply reusable claim, source, visual-integrity, and image-origin routines to multimodal verification, then combine their findings into a concise decision.
---

# Verify a multimodal claim

Use `{claim}`, `{media}`, and `{sources}` to settle the stated task. Follow the
caller's decision labels and schema. Sources can be supplied or retrieved with
permitted tools. A channel name such as direct or inverse does not establish
relevance, correctness, or independence.

## U1. Build the claim and observation record

Use once at the start.
1. Extract the material assertions: actor, action, object, attribution, quantity,
   place, and time. Keep quotations distinct from claims that their content is true.
2. Describe relevant media details independently. Record visible text, speech,
   frame order, and timestamps only when supplied or observed. Keep unknowns open.
3. Map assertions to evidence needs: factual truth, media integrity, or the
   claim-media relationship. Use only the routines that address those needs.

**Branch:** vague, humorous, or figurative wording must retain its stated scope.
Do not add a purpose, identity, or event and then reject that added assertion.

## U2. Check sources against the exact assertion

Use for external factual questions or image-origin evidence.
1. Remove access pages, boilerplate, unrelated snippets, and copied repetitions.
   Match each remaining passage to the event, entities, time, place, and scope.
2. Compare assertion and source fact. Check attribution, units, quantities, and
   whether a statement describes a warning, proposal, allegation, or actual event.
3. Record `supports`, `contradicts`, `insufficient`, or `uncertain`. Preserve
   materially conflicting sources; compare specificity and primary access before
   deciding. Repeated pages from one evidence chain do not count as extra support.

**Branch:** empty retrieval and unavailable URLs settle neither truth nor falsity.
An explicit denial can refute attribution; failure to find a source cannot.

## U3. Inspect a material integrity concern

Use for an explicit authenticity question, a named visual cue, or a matching
source that describes an alteration.
1. Identify medium and locate the disputed region: face, expression, sign, object,
   or geometry. Describe the cue without assuming the caption or an editing method.
2. Check plausible capture, compression, perspective, motion, and medium effects.
   Compare an available original or inspect a relevant crop once if it can settle
   the feature. Match any source account to this specific media.
3. Return the supported integrity finding and whether the changed element affects
   the claim. “No clear cue” does not authenticate the media or verify the event.

**Branch:** cartoons, costumes, ordinary cuts, and low resolution alone do not
establish deceptive alteration. A genuine image can still have a false caption.

## U4. Test the claim-media relationship

Use for a claimed identity, event, action, place, date, or sequence.
1. Pair each relevant assertion with an independent observation: `match`,
   `mismatch`, or `inconclusive`. State the exact conflict for a mismatch.
2. For event identity, distinguish “the event occurred” from “this media records
   it.” Compare distinctive details with candidate origins in supplied evidence.
   A positively identified different origin can refute the pairing despite a real event.
3. For action absence, distinguish a conflicting action from a neutral moment,
   crop, or unsampled interval. Use source context or inspect the relevant interval.
4. For partial disagreement, check the material element and source-media match.
   A shared venue cannot erase a confirmed wrong identity; an unrelated hit cannot
   create one. Missing identifiers leave event identity unresolved.

**Branch:** generic compatibility is weaker than exact event identification.
Speech, subtitles, and screenshot text can repeat the claim without verifying it.

## U5. Aggregate by the decisive evidence

Use after the material questions are checked; do not vote across experts.
1. Deduplicate findings using the same source or visible cue. Preserve which
   assertion each finding settles. A route or source title is not a finding.
2. A demonstrated material contradiction supports rejection. Positive support
   must address the material assertions. Mere lack of contradiction is not support.
3. If a required fact remains open, report `insufficient` or `uncertain` as allowed.
   For forced binary tasks, choose the best-supported option, explicitly retain the
   unresolved point, and avoid an automatic label based on evidence absence.
4. If the caller requests distortion types, assign the primary demonstrated
   mechanism: an external factual error, a material media alteration, or a false
   media-event relationship. An edit causing apparent caption mismatch is primarily
   visual; genuine media from a positively identified different event is cross-modal.
   Keep independent multiple faults explicit and explain the primary choice. Do not
   choose a class just because its expert ran, or always favour or reject cross-modal.

## U6. Return the decision and stop

Keep the caller's required labels early, followed by the decisive basis and one
unresolved point. For ordinary classification, target 80–150 words total. Return
only decisive findings, not a report for every routine, repeated sources, or a
transcript of deliberation. When no tool can resolve the remaining question, state
the limitation and finish. A request for a full audit may use the longer findings
record; it does not require repeating the analysis to reach agreement.

For worked trace examples, narrow exceptions, and provenance, read
[references/routines.md](references/routines.md) when needed.
