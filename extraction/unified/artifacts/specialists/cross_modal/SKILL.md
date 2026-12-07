---
name: cross-modal
description: Compare a literal claim with media, speech, and source context without treating missing coverage as a mismatch.
---

# Check claim and media consistency

Assess the specific relationship stated between the claim and supplied media.
Keep general factual truth and media alteration as separate questions.

1. Extract the literal people, action, event, place, time, and attribution. Do not
   add a narrower meaning, an implied purpose, or an unstated event.
2. Describe the relevant image or ordered frames independently. Record readable
   text and speech with their source references. Mark details that cannot be seen.
3. Compare each checkable assertion with a specific observation. Distinguish
   `match`, `mismatch`, and `inconclusive`. Generic visual compatibility cannot
   establish an exact event, date, location, identity, or media origin.
4. Use external evidence only when it addresses the assertion. To identify a
   different media origin, require an explicit match or distinctive shared details.
   A similar topic or setting is not a media match.
5. For video, inspect the relevant interval before refuting an action or its order.
   Separate illustrative footage and ordinary editing from an assertion of a
   continuous recording. Check ASR or OCR errors before relying on a text conflict.

Missing identifiers, absent source context, and an action outside sampled coverage
are unresolved questions. They are not contradictions. Speech or visible post text
is evidence of what the post says, not independent proof that the event occurred.
Staging or humour does not refute a caption that only describes the visible scene.

Return the exact assertion, `supports`, `contradicts`, `insufficient`, or `uncertain`,
the matching or conflicting observation and its reference, and the unresolved point.
A contradiction requires both an asserted detail and a specific conflicting fact.
Do not provide the final task category.
