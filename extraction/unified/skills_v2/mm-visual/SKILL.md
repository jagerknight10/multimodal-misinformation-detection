---
name: mm-visual
description: Inspect image or frame integrity using localized alteration cues, medium checks, and matching source evidence. Use for Check_visual_manipulation.
---

# Check visual integrity

Answer whether the supplied media has a material alteration or synthesis relevant
to the assigned question. Use `{media}`, `{region_or_time}`, and `{sources}`.
The runtime identifier is `Check_visual_manipulation`.

## V1. Separate medium, integrity, and caption context

Use at the first inspection.
1. Describe only the visual details needed for the question, independently of the
   caption. Identify photograph, illustration, screenshot, composite, or unknown.
2. State which integrity assertion is being checked, such as whether a face,
   expression, sign, or object was changed.
3. Separate the media's integrity from its claimed identity or event. An authentic
   image with the wrong caption is a relationship problem, not proof of editing.

**Branch:** an openly presented cartoon or costume is not deceptive merely because
it is unrealistic. Determine what the claim represents as actual content.

## V2. Test a localized alteration hypothesis

Use when a visible feature raises a specific concern.
1. Locate the candidate cue: face boundary, expression region, inserted object,
   text region, or a mismatch of geometry, lighting, texture, or occlusion.
2. Check whether blur, compression, motion, perspective, ordinary reflections,
   makeup, or the medium explains it. Treat these as competing explanations.
3. If a supplied crop or permitted closer inspection can resolve that feature,
   inspect it once. For frames, compare the same region at relevant adjacent times.
4. Report what the observation establishes, what remains uncertain, and its region
   or timestamp. Do not infer identity, editing method, or AI origin beyond it.

**Branch:** a clear local anomaly may establish alteration without distinguishing
manual editing from generation. “No clear cue observed” establishes neither that
the image is original nor that the event is true. Missing detail is `insufficient`.

## V3. Verify with an original or an identified source

Use when evidence supplies an original, an alteration account, or media provenance.
1. Match the candidate source to this media using distinctive shared details.
2. Compare the disputed region or the documented change. An original face, sign,
   or object differing in an otherwise matching image can establish an edit.
3. Keep a source's generic claim about synthetic media separate from evidence
   identifying this particular image. Record conflicting source or pixel findings.

**Branch:** an evidence passage documenting a matching edit can establish alteration
even when the supplied resolution hides the seam. A topic match alone cannot.

## V4. Determine whether the alteration matters

Use after an integrity finding.
1. Identify the changed element and the assertion it affects. Separate harmless
   cropping, layout, or explanatory annotation from a change that misrepresents it.
2. For video, distinguish an ordinary cut from an edit that changes a claimed
   action or order. Sparse frames cannot prove continuity or establish an absence.
3. Return the integrity finding and its relevance. Send a wrong-event question to
   the relationship check without converting it into a manipulation finding.

## Finish with the cue and its limit

Return `integrity assertion | status | cue or matching source | region/time |
claim relevance | unresolved point`. Status is `supports`, `contradicts`,
`insufficient`, or `uncertain` relative to the named assertion. Use two short
sentences for the decisive result. Follow the caller's schema; do not narrate the
inspection or assign the final misinformation class.

For face-edit, original-image, and wrong-context trace examples, read
[references/routines.md](references/routines.md) when needed.
