# Routing routines: construction and examples

The original router was a fixed policy in `build_specialists_local.py`, not a
separately learned router. R1–R4 are an editorial composition of the verified
responsibilities of the three experts and observed routing failures. No learned
router accuracy or new extraction run is claimed.

## R1 and R2: route a question, not an input type

The original broad image-caption trigger activated cross-modal review almost
everywhere. The routing-bias diagnosis and revision reviews show why selected
experts must have distinct verification questions. A route may be useful even if
the check later supports the claim. Never select from the expected reference class.

## R3: examples derived from stored TRUST-Instruct records

- `16724-Refute`: a screenshot asserts an official order. Question: did the ministry
  issue that order? Textual review checks the attribution. Screenshot presence alone
  adds no visual-integrity or image-event question.
- `10848-Refute`: evidence describes replacement of a face in a specific photo.
  Visual review checks the alteration. Add factual attribution review only if a
  distinct claim about who met whom must also be checked.
- `451561-fake`: two candidate event origins are supplied for a burning scene.
  Cross-modal review compares the media-source match and the captioned event.
- `89803-fake`: a convention image has an uncertain year. Ask cross-modal review
  to identify the instance. An unresolved date cannot be turned into a prior Fake
  decision in the router.

These examples state reusable questions, not correct route labels supplied by the
dataset. The reference IDs remain in development material only.

## R4: handoff and stopping

Pass the literal assertion, media reference, available source references, and the
open question. Do not pass a guessed answer. A missing source can justify retrieval
when permitted; more frames cannot answer a purely administrative factual question.

Token-limit failures in stored DeepSeek and Ornith responses motivate a single
handoff and concise findings. A brief visible answer cannot guarantee a small
internal reasoning budget; model output limits remain a separate runtime setting.
