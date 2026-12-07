---
name: mm-cross-modal
description: Verify the claimed relationship between a caption and media, including event identity, actions, and reused images. Use for Check_cross_modal_consistency.
---

# Check claim and media consistency

Answer whether `{media}` depicts the literal relationship in `{claim}`. Use
`{sources}` to resolve identity and origin when relevant. The runtime identifier
is `Check_cross_modal_consistency`.

## C1. Compare assertions with independent observations

Use for a stated relationship between the claim and the media.
1. Extract only the people, action, object, setting, time, and attribution asserted.
   Mark missing elements as unspecified. Preserve broad and figurative wording.
2. Describe the relevant visible content independently. Separate observable
   attributes from inferred identity, intent, emotion, or purpose.
3. Pair each material assertion with an observation: `match`, `mismatch`, or
   `inconclusive`. A mismatch requires an observable conflict; generic similarity
   can support compatibility without identifying an exact event.

**Branch:** a short caption can still make a checkable claim. Use its actual
content, not a length threshold. Do not fill missing details from source metadata.

## C2. Verify the event instance and image origin

Use for named people, repeated events, specific places, dates, or suspected reuse.
1. Distinguish evidence that the claimed event occurred from evidence that this
   media records it. Inspect supplied direct and inverse results for both roles.
2. Match the source to this media through a matching image or distinctive scene
   details. Test competing event instances, including dates, rather than taking
   the first same-topic hit as confirmation.
3. Compare the identified origin with the caption. A positively identified
   different event, person, place, or date establishes the corresponding mismatch.

**Branch:** several possible origins, a missing banner, or absent identity markers
leave the origin unresolved. They do not establish a different origin. A source
identifying this media can outweigh general evidence that the claimed event exists.

## C3. Separate neutral action absence from contradiction

Use when the caption names an action that is not clearly depicted.
1. Determine whether the image shows the action, a conflicting action, or a neutral
   moment compatible with it. Consider framing and occlusion.
2. If neutral, use relevant source context; do not reject the action just because
   the selected image does not show its peak moment.
3. If conflicting, state the exact asserted action and incompatible observation.
   For video, inspect the relevant interval before judging order or absence.

**Branch:** genuine footage can be illustrative. A continuous-event claim requires
stronger temporal evidence than an illustrative caption. OCR or ASR errors must be
checked before using their text as a conflicting observation.

## C4. Handle partial matches and evidence noise

Use when some elements match and others disagree.
1. Identify whether the differing element is essential to the literal claim.
   Shared venue or subject matter does not resolve a named-person conflict.
2. Check whether the conflicting source actually identifies this media; unrelated
   search results contribute nothing. A single unrelated person in search is not
   proof that the caption names the wrong person.
3. Preserve supported and unresolved clauses separately. Visible post text,
   subtitles, or speech establish what was displayed or said, not its truth.

## Finish with the exact relationship

Return `assertion | match/mismatch/inconclusive | observation/source reference |
unresolved point`, with the corresponding `supports`, `contradicts`,
`insufficient`, or `uncertain` finding. Use two short sentences for the decisive
relationship. Keep image alteration and external factual truth as separate
findings. Follow the caller's schema; do not assign the final distortion class.

For paired examples and corrected event-instance rules, read
[references/routines.md](references/routines.md) when needed.
