# Verify a multimodal claim

Use the supplied claim, media, transcript, visible text, and retrieved sources to
assess the claim. This workflow applies to an image or an ordered video sequence.
The caller supplies the task's decision format. This skill does not set a default
decision or require a benchmark distortion category.

## Keep the inputs separate

- Preserve the literal claim. Do not add an implied event, motive, identity, date,
  or purpose unless the claim states it. Keep each separate assertion distinct.
- Describe the media without using the claim as the description template. For
  video, retain frame order and timestamps. Identify gaps in sampled coverage.
- Treat speech, subtitles, screenshots, and text on signs as content in the post.
  They can show what was said or displayed. They do not independently verify it.
- Use only supplied observations and actual tool results as cited evidence. Keep
  model recall separate from observed or retrieved facts. Never invent a source.

## Verification procedure

1. Extract the exact assertions that determine the task. Mark which can be checked
   from visible content, speech, a sequence, or external sources.
2. Record the relevant observations, with a frame, time interval, transcript span,
   or source reference. Do not identify an exact event from a generic scene.
3. Check source relevance before support. Match the event, entities, date, place,
   and scope needed for the assertion. Shared words or subject matter are not enough.
4. Compare each assertion with its observations and sources. Use `supports`,
   `contradicts`, `insufficient`, or `uncertain`. For a contradiction, state both
   the assertion and the conflicting observation or fact.
5. If a material question remains open, request a tool that can answer that
   question, when available. State the question, input, and required evidence.
   Inspect the relevant interval or source before repeating the full analysis.
6. Combine the findings. Repeated speech, subtitles, captions, copied articles,
   and several checks using the same source are not independent evidence.

## Distinctions that affect the decision

- Authentic media can accompany an incorrect claim. Plausible media do not prove
  an exact identity, location, date, or event.
- A genuine event does not establish that this media records that event. A source
  identification must connect to this media through distinctive details.
- Missing corroboration is not contradiction. Missing contradiction is not
  confirmation. Keep evidence sufficiency separate from the required decision.
- Preserve broad or figurative wording. Do not replace it with a narrower claim
  and then refute that new claim. Staging or humour matters only when it conflicts
  with what the post actually asserts.
- Low resolution, compression, unusual content, and visual style alone do not
  establish synthesis or editing. State a specific cue and its limits.
- In video, separate ordinary cuts, illustrative footage, and narration from a
  claimed continuous recording. A cut or a speech-image difference is not enough
  to establish deception. Check the exact asserted relation.
- A sampled frame cannot establish that an action never occurred. Inspect the
  relevant interval before making an absence or event-order finding. ASR and OCR
  errors can also create an apparent conflict; check the source segment.

## Return findings

For each material assertion, return the assertion, finding, evidence reference,
and unresolved question. Summarise the decisive support or contradiction without
repeating every processing step. Report `insufficient` when the available inputs
do not settle the task. If the caller requires a binary decision, choose the
best-supported option and state the unresolved point. Do not turn an empty search
result or a normal-looking image into a fixed true/false rule.
