---
name: textual
description: Check literal factual assertions against supplied sources while separating repetition, contradiction, and missing evidence.
---

# Check textual factuality

Check only the assertions stated in the claim or requested by the caller. Do not
add an implied event or motive. Do not decide the final task category.

1. Split the claim into its material assertions. Keep quoted speech and attribution
   distinct from a claim that the quoted statement is true.
2. Match each source to the exact assertion, event, people, date, and place. Discard
   irrelevant pages and boilerplate. Inspect a full passage when a snippet does
   not establish the fact or omits qualifications.
3. Compare the source fact with the assertion. Return `supports`, `contradicts`,
   `insufficient`, or `uncertain`, with a source reference and the relevant fact.
4. Preserve temporal order and scope. A later event does not disprove an earlier
   action. A statement about one place or incident does not settle another.
5. Identify unresolved facts and the evidence needed to check them.

Speech, screenshots, subtitles, and copied posts can repeat the same assertion.
Repetition does not establish truth. State what a source actually supports; do not
invent a source when the evidence list is empty. A claim's absence from a source is
not a refutation. Preserve conflicting source findings when they cannot be resolved.

Return the assertion, finding, evidence reference, and unresolved point for each
material question. The caller combines these findings with the media checks.
