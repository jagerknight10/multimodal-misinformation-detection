# Unified workflow: development references

Use U1–U6 in the main skill during ordinary execution. This reference records why
the routines exist. Read an expert reference only when its conditional detail is
needed; do not concatenate the full reference library into every model call.

| Routine | Trace-based process | Detailed example |
|---|---|---|
| U1 | Claim decomposition and independent image description | [C1](../../mm-cross-modal/references/routines.md) |
| U2 | Relevant source matching, attribution, and non-contributing evidence | [T1–T4](../../mm-textual/references/routines.md) |
| U3 | Localized manipulation inspection, original/source comparison, medium distinction | [V1–V4](../../mm-visual/references/routines.md) |
| U4 | Image-origin verification, neutral action absence, partial mismatch | [C2–C4](../../mm-cross-modal/references/routines.md) |
| U5 | Evidence-based aggregation with explicit unresolved assertions | Examples below |
| U6 | Short final findings and termination | Runtime-failure correction, not an induced accuracy claim |

## U5: three findings that must remain distinct

1. `6744-Support_Multimodal`: the supplied context supports an attributed chess
   story. Support concerns that report; its light tone does not refute it.
2. `167300-fake`: event-source information conflicts with the depicted scene even
   though the trace separately finds no manipulation. Genuine media need not be
   the media of the claimed event.
3. `23578-Support_Multimodal`: the image and unrelated news roundup cannot settle
   vaccine-trial details. This is unresolved rather than a factual contradiction.

These are summaries of source responses, not fresh verification of their images.
Development trace IDs and reference labels never enter the runtime decision.

## Revisions to aggregation

The original ledger mixes alignment-only Real, missing-identifiers Fake, and
Insufficient decisions. These branches cannot all be universal rules. V2 retains
the underlying comparisons and returns their evidence status before a task verdict.
It also removes majority voting across correlated checks.

The MMFakeBench refinement review shows that automatically preferring visual
distortion can displace an independently false textual claim. U5 therefore chooses
the demonstrated mechanism and keeps independent faults explicit. The rubric for
a single benchmark label belongs to the caller; its ground truth is not evidence.

## Scope of this revision

The original induction used image references and textual assistant trajectories,
not fresh visual inspection by the extractor. The new skills recover and revise
those procedures; they do not train new visual detectors. Time intervals, repeated
source handling, and tool/stopping contracts include explicit editorial extensions.
The evidence index and `pattern_provenance.json` distinguish these origins.
