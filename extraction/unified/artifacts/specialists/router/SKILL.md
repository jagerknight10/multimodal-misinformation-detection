---
name: router
description: Select verification checks and evidence requests for a claim with an image or video. Route questions without deciding the final verdict.
---

# Route multimodal verification

Select checks that can answer specific questions about the supplied claim. Route
selection is not a decision about truth, manipulation, or a distortion category.

## Read the task

1. Extract the literal assertions. Do not add unstated context or infer a narrower
   meaning from an ambiguous caption.
2. Read the available media observations, frame times, transcript, visible text,
   and source references. Note what is absent or has not been inspected.
3. For each material assertion, identify a question and the input that can answer
   it. Separate factual truth, media integrity, and the claim-media relationship.

## Select checks

- `Check_textual_factuality`: check a specific factual assertion against relevant
  sources. When sources are absent, request retrieval if available; otherwise
  record an unresolved question. A repeated claim in speech or on a screenshot is
  not independent corroboration.
- `Check_visual_manipulation`: inspect a specific possible alteration or synthesis
  cue. Name its frame or region. Low quality or a generic uncertain impression is
  not a cue. Use a closer inspection when it can resolve a named ambiguous detail.
- `Check_cross_modal_consistency`: compare a literal assertion with a specific
  visible action, identity, readable text, transcript statement, or event sequence.
  Exact place, date, or media origin can require a source match. Do not select this
  check only because media and text are both present.

A sequence question can be checked with the unified workflow after interval
inspection. No separate video specialist is required at this stage.

## Select evidence requests

Request only tools exposed by the caller. Tie every request to one material open
question. Use a time interval for an action or order question; a frame or region
for unreadable text; audio transcription for an unresolved spoken statement; and
search for external context or media origin. Do not request a tool whose result is
already supplied unless a stated quality problem requires another check.

Generic or illustrative footage may leave an assertion unresolved. Do not route
every case to all checks to seek agreement. Do not select a check based on the
expected final category. Do not create a finding before the check runs.

## Handoff

Return the selected check identifiers, one question per check, the available
evidence references, and any unresolved questions or tool requests. An empty check
list is valid when no available check can answer a specific question. Explain the
limitation rather than force a route. Use the caller's structured output format.
