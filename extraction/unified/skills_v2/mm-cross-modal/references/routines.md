# Cross-modal routines: source examples and limits

These examples summarize stored TRUST-Instruct traces. They are not independently
verified descriptions of the original media. See `evidence/trace_index.json` in the
bundle for the full records; never use development IDs as classification evidence.

## C1: a short caption can leave some checks open

`99167-real`: a short caption names Gordon Satterly and his age. The trace cannot
identify him from the short text alone, then uses source captions describing the
scene. Retain source-based disambiguation. Require an actual match before accepting
identity; repeated captions are not necessarily independent sources.

## C2: event occurrence is different from image origin

`451561-fake`: a claim names protesters in Kinshasa. The trace describes a scene
that instead aligns with inverse evidence about a Brazilian fire. The reusable
operation is to compare distinctive scene details with the alternative source,
then test its place/event against the caption.

`89803-fake`: the trace sees Michelle Obama at a convention and mixed 2008/2020
search references. It concludes Fake because the image lacks year identifiers.
Retain the event-instance check, but reject that conclusion as a universal rule.
Multiple possible dates mean unresolved origin until a source or visible detail
identifies a conflicting date.

## C3: pair action absence with a neutral counterexample

`125127-fake`: the trace describes Pope Francis without the captioned guide-dog
interaction and rejects the pairing. `300990-real` describes Hillary Clinton at a
formal event but not visibly at the captioned roundtable, then accepts the item.

The useful distinction is whether an observation contradicts the stated action or
merely fails to show it. Check framing, moment, and source context. Neither every
absent action nor every plausible scene justifies a fixed verdict.

## C4: partial matches do not resolve material identity

`187828-real`: concert evidence names Lil Wayne while the caption names Nicki
Minaj. The trace accepts from venue and theme. Retain per-element comparison;
shared venue does not resolve identity. Also do not reject the caption merely
because an unrelated search hit names another performer.

`199961-fake` and `93322-fake`: generic court or press scenes accompany captions
about named people. The useful question is whether a matching source identifies
the actual subject. Unknown identity alone is not an alternative identity.

The former `unconfirmed_entity_image_fake`, `event_instance_visual_tie`, and
`specific_interaction_visual_tie` rules are narrowed by the neutral-action branch.
Frame order, transcript scope, and ASR/OCR checks are explicit video extensions,
not findings extracted from the original image trajectories.
