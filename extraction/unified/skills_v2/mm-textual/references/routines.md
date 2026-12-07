# Textual routines: source examples and limits

These are simplified accounts of saved TRUST-Instruct responses. They document
the extraction basis, not newly verified facts. Row IDs locate development records;
they must not be treated as evidence or sent as answer hints at inference.
The bundle's `evidence/trace_index.json` locates the full source records.

## T1 and T2: separate compatibility from factual support

`6031-Support_Multimodal`: a claim describes Melania Trump meeting students at a
named Delhi school. The trace describes a compatible classroom image but an
unavailable evidence page. It then calls the item Real from alignment alone.

Reusable process: decompose person, action, and school; inspect the available
passage; reject page errors as non-contributing; record what the image can establish.
Correction: the missing source cannot confirm the named identity or school. Retain
that uncertainty instead of adopting the trace's alignment-only verdict.

`23578-Support_Multimodal`: the claim concerns vaccine-trial approval and sites.
The evidence is a broad COVID news roundup. The trace reports Insufficient.
Reusable branch: shared topic is not support for a specific trial or approval.

## T3: attributed authority and recycled context

`16724-Refute`: a forwarded message claims a ministry made coronavirus posts
punishable and names an official. The trace identifies supplied evidence denying
both the order and the attribution. Compare the attributed order with the explicit
denial; the message screenshot does not independently corroborate the order.

`6527-Refute`: a recycled lockdown list is checked country by country against
dated restrictions. Preserve the distinction between complete lockdown, partial
restrictions, and easing. The age of a message alone does not refute every clause.

## T4: humour and conflicting material

`6744-Support_Multimodal`: the finger-exercise story about preparation for a chess
match has a light tone, while the supplied context supports the attributed story.
Reusable branch: verify the attribution; do not reject a report from tone alone.

The stored `tone_satire_screening` and `context_refuted_fake_verdict` rules are
narrowed. Satire is an interpretation of the assertion, not a universal Fake label.
Boilerplate is irrelevant unless an actual document comparison establishes a
specific false attribution. Handling unresolved source disagreement is an editorial
extension; the old ledger explicitly listed it as an uncertainty.
