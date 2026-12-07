# Routing refinement, revision 2: matched-case review

## Results

Revision 2 uses the same 24 prior routed errors as revision 1. This permits a
prompt-version comparison on the same cases; it is not an unbiased benchmark sample.

| Condition | Four-way class correct | Binary judgement correct | Cross-modal predictions |
|---|---:|---:|---:|
| Baseline | 14/24 | 17/24 | 1/24 |
| Original routed | 0/24 | 16/24 | 24/24 |
| Routed revision 1 | 9/24 | 15/24 | 10/24 |
| Routed revision 2 | 10/24 | 16/24 | 5/24 |

By class, revision 2 got 1/8 Real, 2/8 textual, and 7/8 visual cases right. It
improved visual classification from 2/8 in revision 1 to 7/8. Textual classification
dropped from 6/8 to 2/8. Real classification stayed at 1/8. Binary accuracy changed
little: revision 2 matched the original routed result and remained below baseline.

The cross-modal label was less common, but the route still selected the cross-modal
specialist for **all 24 cases**. The router remains non-selective; the aggregator now
uses fewer cross-modal labels. Revision 2 selected the visual specialist in 13 cases,
up from 5 in revision 1. This helped on the visual cohort.

## Why the visual cohort improved

The initial image screen found visible editing or synthesis cues, and the visual
specialist then identified the cue. It correctly assigned visual distortion in
`serper-607`, `serper-636`, `serper-601`, `serper-640`, `serper-667`, and `serper-697`.
The model moved these cases away from cross-modal. This supports the visual-screen
step: it helps when the manipulation cue is visible and specific.

`serper-690` also remained correctly visual. Its image has an unmistakable impossible
visual event. These cases give the visual specialist a clear basis for the decision.

## Why textual classification dropped

The new visual screen found possible synthesis in several textual cases. The
aggregator then preferred visual even when the benchmark class was textual:

- **serper-557, quintuplets:** the model found an AI-generated infant image and chose
  visual. It also found that the text claims quintuplets while the image shows two
  infants. The ground-truth class is textual. The aggregator needs to distinguish an
  image that is illustrative or separately edited from the false factual claim that
  determines the benchmark label.
- **serper-581, Houston restaurant:** the model found garbled signage and image
  artifacts, then chose visual. The caption also makes the independently false claim
  that “Houston” is a century-old restaurant. The ground-truth class is textual.
- **serper-562, cancer antidote:** the visual screen flagged a stylized lab image and
  the model chose visual. The caption's unsupported claim about an antidote in 2019
  was not established as false by the supplied evidence. Here the route needs a
  relevant textual source before it can support textual distortion.
- **serper-333, Weekly Idol:** the model chose visual for an AI-looking image. It then
  said the textual claim about Yoo Jae Suk was correct, using general knowledge even
  though the supplied evidence did not address the claim. The ground-truth class is
  textual. This exposes a need to keep evidence-based findings separate from model
  prior knowledge, and to check the caption independently.

Revision 2 therefore corrects a cross-modal bias in part, but introduces a visual
class preference when an image appears synthetic. It needs a primary-cause rule that
does not let a secondary visual artifact replace a directly refuted textual claim.

## Why Real cases remain difficult

Only `serper-233` changed to the correct Real label. The other seven remain Fake:

- **serper-233, riding on the beach:** revision 2 preserves the broad meaning of
  “riding,” accepts horseback riding as a valid interpretation, and returns Real. This
  fixes revision 1's bike/surfboard assumption.
- **serper-272, snails:** the model still reads a playful caption as a precise claim
  about an interaction. The image does not prove that a small snail is “trying to keep
  up,” but that absence is not evidence of contradiction.
- **serper-270, mural:** the model still infers the purpose of a post from the image.
  The image cannot show that an official posted it to demonstrate government action.
- **serper-276, missing “yearold”:** the model continues to read the truncated phrase
  as a missing child, although the image shows an older woman. The caption omits the
  age value. The model should preserve that uncertainty.
- **serper-171, Taser:** revision 2 changes a correct Real label to textual Fake. It
  treats evidence about Farmer being handcuffed after the incident as proof he was not
  walking away when he was tased. This is a temporal inference error.
- **serper-78, verdict location:** the model again trusts evidence about a different
  not-guilty verdict in Dedham. Similar topic wording is not enough to make that source
  relevant to the Sanford claim.

The Real errors now show two separate causes: unsupported visual inferences and
textual evidence that does not match the exact event.

## One visual false negative

`serper-622` is a visual ground-truth case. Revision 2's initial screen reports no
clear manipulation cue, so it does not select the visual specialist. It then treats
generic mental-health search results as support for the caption and returns Real.
This is a screen sensitivity failure combined with irrelevant evidence. The image is
not an obvious manipulation, so this case should remain in future visual checks.

## Conclusion

Revision 2 reduces cross-modal predictions from 10/24 to 5/24 and raises visual class
accuracy from 2/8 to 7/8. It also lowers textual class accuracy from 6/8 to 2/8 and
does not fix the Real cohort. The visual screen works for clear editing cues. The
aggregator still needs a primary-cause rule for samples with both false text and
synthetic imagery. The router also still selects cross-modal in every case, so its
route criteria have not yet become selective.

The raw inputs, full model responses, route choices, and old predictions are stored
in this folder. The revised prompt and skills are identified by the hashes in
`config.json`.
