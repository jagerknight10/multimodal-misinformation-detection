# Training annotation audit — 20 December 2026

Actual release-file checks support a small FakeVV + GroundLie360 experiment. The raw training files cannot be passed directly to the model. The final mixture, archive pool and split membership remain to be fixed before full training.

## Inspected sources

- FakeVV training annotation repository at [revision 885b0de744f2b20542be936997e4240c7d38836c](https://huggingface.co/datasets/fanrui00/fact-r1-train-jsons/tree/885b0de744f2b20542be936997e4240c7d38836c): README, GRPO rows, long-CoT rows and title metadata. The source README documents original titles, modified titles and generated captions separately.
- [Official FakeVV test annotations](https://github.com/zfr00/Fact-R1/blob/main/data_config/fakevv_test_data.json), Git blob `bbf3551b3789106cd4ea6b7452f570b8d4f7d760`.
- [GroundLie360 CSV](https://github.com/yangbingjian/GroundLie360/blob/main/dataset/data.csv), Git blob `54934805b31bd6d129b66870ee171aefa3c7a6e2`.

Each downloaded file was below 200 MB. Temporary files on disk stayed below 200 MB at one time. The larger long-CoT file was deleted before other metadata were fetched. Downloaded annotations and derived trial manifests were deleted after analysis. Only aggregate findings and code fixtures remain. No training videos, video archives or pretrained model weights were downloaded. No model ran or trained.

## FakeVV GRPO release

| Task field | Rows |
|---|---:|
| `fakevv` | 9,999 |
| `fakett` | 1,686 |
| `fakesv` | 3,081 |
| `caption` | 5,000 |
| `ocr` | 2,385 |
| Total | 22,151 |

The README's statement that FakeTT/FakeSV training data are not displayed does not match this file's task fields. Exclude those rows from the FakeVV import. Their presence does not establish which FakeTT/FakeSV split each row belongs to.

The FakeVV rows use `image`, `problem`, `solution` and `task`, rather than the test release's `images` and `messages`. The solution starts with `Yes` or `No` and can include a manipulated entity on another line. Only the first-line verdict is a target for this importer. The entity string and output instructions are excluded from model inputs.

There are 5,001 candidate source videos. Comparing the declared verdict against the original/modified title fields found 169 conflicting rows across 151 sources. A conflict is not proof that one particular file is correct. The importer excludes the entire source and never flips a label. After removing conflicts and incomplete pairs, 4,847 videos remain, with one real-title and one fake-title example each: 9,694 examples. A temporary CLI check with `--max-videos 2500` produced 5,000 examples, balanced between verdicts. That check did not choose a final training cohort.

Speech is supplied in 7,576 of the 9,999 FakeVV prompts; 2,423 omit it. No within-source transcript mismatch was found. Missing speech stays missing. Original articles and generated captions are not substituted for a transcript.

The new `import-fakevv-grpo` command requires title metadata and the complete official test annotation file. It keeps complete agreeing pairs, excludes auxiliary tasks and test sources, records excluded-source reasons and hashes the source files. Forensic, visual-evidence and mechanism labels remain unknown on these rows. The check establishes consistency with the released construction labels, not independent factual truth or visual support.

## Title metadata and test exclusion

The title metadata contains 58,837 rows over 58,829 video IDs, with eight repeated IDs. Some duplicates carry different title variants. One modified title is empty, and fourteen original/modified titles match after whitespace, case and trailing-period normalization. Do not assume every metadata row provides a valid pair.

The official test annotation contains 2,000 examples over 997 source videos. All 997 source IDs also appear in the title metadata. This metadata is not a train-only manifest. No official test source appeared among the GRPO FakeVV classification sources or the long-CoT classification sources checked here. Exclusion remains mandatory rather than relying on that observation.

The long-CoT file has 63,069 rows: 42,415 title-verification rows and 20,654 other prompts. Its title-verification subset covers 21,211 video IDs. This is not the paper's entire training scale. Its generated reasoning was inspected only for format/counts and is not imported as verified supervision.

## GroundLie360 release

The CSV contains 2,044 target videos: 995 real and 1,049 fake. Type labels overlap.

| Fake type | Positive target videos |
|---|---:|
| False title | 815 |
| False speech | 175 |
| Contradictory content | 189 |
| Unsupported content | 430 |
| CGI | 203 |
| Temporal edit | 88 |

Twenty-nine clips have both contradictory and unsupported content. The two labels must remain independent. Real clips leave unsupported-content status unknown in our import. Type labels do not give decisive-frame timestamps. The actual title-span field is `title_third_level_annotation`, with entities such as `contradictory` and `unsupported content`. The importer now retains it rather than looking only for alternate names.

The largest CSV field is 274,913 bytes, above the Python CSV reader's default limit of 131,072. The original reader failed on the actual release. The corrected reader passed the complete CSV and restores the prior process-wide limit after reading.

The CSV has no train/val/test column, and ten target videos have no usable publication date. The paper describes a supervised 70/15/15 ratio; the inspected CSV does not supply exact membership. Do not treat a fresh partition as the paper's exact split.

The fields `debunking_videoid`, `original_videoid` and `evidence_videoid` link 599 target rows to other clips. There are 588 distinct referenced auxiliary IDs outside the target set. The relation graph has 1,848 components containing target clips; the largest contains ten target clips. These relations are retained and checked across splits, including cases sharing an auxiliary video. They do not establish a complete cross-dataset event annotation.

## Storage and remaining cluster checks

The user's cluster inventory reports about 959 GiB of FakeVV training videos in roughly 12 GiB gzip tar archives. The earlier 5–8 GB subset estimate is unverified and must not guide allocation. Randomly choosing video IDs can spread the selection across many archives. Inspect a bounded archive pool and its category/date coverage before fixing the subset. Record retained video bytes, temporary archive space, scan caches and model weights separately.

The legacy `download-media --hf-split train` command assumed individual MP4 URLs that this release does not expose. It now stops with an explicit archive instruction. Archive member layout and extraction remain cluster checks. The individual-file test downloader is unchanged.

Still required: actual video availability and byte/perceptual overlap, cross-dataset event review, held-out mask quality, a recorded split protocol, final mixture weights, matched controls and the real-backbone GPU smoke check. Different source IDs do not prove that footage or events differ. Existing FakeVV benchmark results must not select checkpoints or preprocessing settings.

## Verification

Full-file parser checks verified the above counts and the trial 2,500-video import. Fifty-two offline tests passed; three cluster model/media tests were skipped. Four initial failures in the broader replay tests came from a missing local `trafilatura` installation. Installing the declared dependency into the temporary test directory resolved them; the temporary dependencies were then removed. No production fallback or missing-dependency bypass was added.

Source SHA-256 values for reproduction:

- GRPO: `c640403b9afcd7042cc6678ad3e28939f8e96d97ba228487638101d01aea7bf0`
- Title metadata: `03f7d75fa8a61ea1bcd8c295890b3d69210cd2c7282a2a7c8a5a7a3ab17d7448`
- Long-CoT: `375f1b280e4eb92817468bebf4341addbf08599157aecddbd67460248cb4c5b7`
- Official test annotation: `795d25a262d1f4ca1b53b6640abf185cec01a4475c06420962797e638afd9531`
