# Routed zero-evidence override analysis

This is a counterfactual post-processing analysis. It does not change the saved model outputs.

**Rule:** set the routed verdict to `true` for every sample with zero extracted text evidence. The rule is applied to all such samples without using their reference labels.

- Samples: 70 (25 true, 45 false)
- Empty evidence: 28; already correct before the rule: 15
- Routed errors before the rule: 19 (6 true-to-false, 13 false-to-true)

| Metric | Original routed | Zero-evidence → true |
|---|---:|---:|
| Accuracy | 72.9% | 57.1% |
| Macro-F1 | 71.9% | 57.0% |
| True recall | 76.0% | 88.0% |
| False recall | 71.1% | 40.0% |
| True precision | 59.4% | 44.9% |

The rule fixes three true samples that were called false. It also changes 14 correctly predicted false samples to true. Net accuracy falls by 11 samples.

## Routed errors

| Index | Reference | Routed | Evidence | What failed |
|---:|---|---|---:|---|
| 7 | true | false | 1 | Treats lack of event proof as false and adds an unsupported misattribution claim. |
| 8 | true | false | 0 | No evidence; the model explicitly defaults an unverified claim to false. |
| 12 | true | false | 1 | The only retrieved page is unrelated; the model treats missing corroboration as false. |
| 13 | true | false | 5 | Adds a baptism claim that is not in the caption, despite saying the literal image matches. |
| 18 | true | false | 0 | No evidence; treats a stylized image and missing context as grounds for false. |
| 20 | true | false | 0 | No evidence; asserts manipulation or visual mismatch without a specific cue. |
| 26 | false | true | 0 | No evidence; accepts a plausible scene and cites context that is not in the evidence bundle. |
| 30 | false | true | 0 | No evidence; accepts visual plausibility although the event relation is inconclusive. |
| 31 | false | true | 0 | No evidence; claims a tweet verifies the event despite an empty evidence bundle. |
| 32 | false | true | 0 | No evidence; accepts a generic rally scene without identifying the group or location. |
| 40 | false | true | 0 | No evidence; treats matching leaflet text as proof of authenticity. |
| 41 | false | true | 1 | One source; treats visual plausibility as support for the specific context. |
| 42 | false | true | 5 | Five sources; treats retrieved material and shirt appearance as support, but misses the false label. |
| 44 | false | true | 0 | No evidence; accepts the literal scene without verifying its context. |
| 46 | false | true | 0 | No evidence; infers the bird-photography event from a plausible scene. |
| 50 | false | true | 11 | Eleven sources; broad famine context does not identify this image, but is treated as support. |
| 58 | false | true | 0 | No evidence; states that a source supports the claim despite an empty evidence bundle. |
| 60 | false | true | 0 | No evidence; states that textual evidence supports the event despite an empty evidence bundle. |
| 62 | false | true | 0 | No evidence; treats a static image of a screen as proof that the event was live. |
