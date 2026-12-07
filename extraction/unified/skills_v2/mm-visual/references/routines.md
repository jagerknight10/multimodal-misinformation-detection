# Visual routines: source examples and limits

Examples below describe saved TRUST-Instruct responses, not a fresh inspection of
their images. Full records are indexed in the bundle's `evidence/trace_index.json`.
Development IDs and reference labels are not runtime evidence.

## V1 and V2: name the alteration, not just suspicion

`653252-face_attribute`: the trace identifies an altered mouth expression. The
useful operation is a localized expression check followed by a statement of what
the change affects. Its certainty is not inherited without inspecting the media.

`416830-face_swap`: the stored response says the face was swapped, but gives no
detailed cue. The trace supports the kind of check, not an operational detector.
V2 therefore requires the actual region and a defensible cue or matching source.
It does not claim the dataset taught a reliable face-swap detector.

`1947original` and `913-original`: the traces declare images original because
no editing is detected. Preserve the image inspection but narrow the conclusion to
“no clear cue observed” unless provenance establishes more.

## V3: a matching source can establish an edit

`10848-Refute`: the supplied account says an image of Adam Schiff and his father
was altered by replacing the father's head with Jeffrey Epstein's. Compare the
specific source-image match and disputed face. This is an integrity question even
though it also changes the apparent identity relationship.

## V4: distinguish altered media from genuine media in the wrong context

`167300-fake`: a caption concerns civil-rights leaders meeting President Kennedy.
The trace describes a different, modern gathering while separately reporting no
manipulation. The useful distinction is wrong event versus altered pixels. Preserve
separate findings; do not route a contextual mismatch into a visual-edit verdict.

`1567669-fake`: a troop-count claim accompanies a cartoon about another topic.
The trace inconsistently calls the image both a cartoon and a real photo. Retain
medium identification and relevance checking; reject that inconsistent provenance
claim. Illustration alone is not deception unless the task asserts actual footage.

Capture/compression alternatives, cue localization, and materiality checks are
editorial safeguards. Adjacent-frame checks extend the workflow to video; they
were not induced from image-only TRUST-Instruct records.
