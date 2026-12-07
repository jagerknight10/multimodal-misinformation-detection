---
name: mm-textual
description: Verify factual claims, quoted sources, dates, quantities, and attribution against relevant evidence. Use for Check_textual_factuality.
---

# Check textual factuality

Answer the assigned factual question. Use `{claim}`, `{sources}`, and any supplied
media context. Keep claim truth separate from whether this image records it.
The runtime identifier is `Check_textual_factuality`.

## T1. Build the assertion to evidence match

Use for every factual check.
1. Split the claim only where assertions can have different truth values. Retain
   the stated actor, action, object, quantity, place, time, and attribution.
2. For each material assertion, locate a passage about that same event and scope.
   Check whether the passage states the fact or merely repeats the allegation.
3. Assign `supports`, `contradicts`, `insufficient`, or `uncertain`. For a
   contradiction, pair the exact assertion with the conflicting source fact.

**Branch:** a source about the same topic but a different event is non-contributing.
Support for one clause does not establish the other clauses. An illustrative image
cannot verify an external factual assertion.

## T2. Remove retrieval noise before deciding

Use when the evidence contains snippets, mixed search hits, or scraped pages.
1. Separate article content from menus, error pages, access checks, advertisements,
   and unrelated news roundups. Check the available passage before using its title.
2. Retain the passage that addresses the material assertion. Identify copied
   reports and repeated posts as one evidence chain.
3. If no passage remains, record the assertion as unresolved. Request a targeted
   source only if tools are available and the caller permits retrieval.

**Branch:** a missing page cannot establish that a named report never existed.
An explicit source denial can refute attribution; an unavailable URL cannot.

## T3. Check attribution, scope, and time

Use for quotations, institutional claims, statistics, and recirculated messages.
1. Separate “person said X” from “X is true.” Check speaker, document, quotation
   boundaries, and whether the statement is a warning, proposal, or recorded event.
2. Align event date with event date; publication or repost date can differ. Preserve
   earlier and later states rather than treating change as a contradiction.
3. Compare quantities with their units, denominator, location, and time interval.
   Reject only the clause actually contradicted; keep the rest of the finding.

**Branch:** a general precaution does not prove a specific occurrence. A recycled
message requires a demonstrated date conflict, not simply an old source.

## T4. Resolve tone and conflicting evidence

Use when humour, figurative language, or source disagreement affects interpretation.
1. Preserve the literal assertion and its stated intent. A light tone does not
   make a factual report satire; explicit parody context can limit what is asserted.
2. For disagreeing sources, compare event identity, time, specificity, primary
   access, and whether one corrects another. Do not count copied reports as votes.
3. If the conflict remains material, return `uncertain` with the unresolved clause.

## Finish once the material assertion is settled

Return one compact finding per distinct material question:
`assertion | status | source reference + decisive fact | unresolved point`.
Use at most two short sentences per finding. Report findings rather than a narrated
execution of T1–T4. Follow the caller's schema. The caller makes the final verdict
and any distortion-class decision; this expert does not supply a default label.

For worked trace examples and the limits of the original rules, read
[references/routines.md](references/routines.md) when needed.
