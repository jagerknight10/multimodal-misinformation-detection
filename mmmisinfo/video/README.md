# Video misinformation code

Run the no-skill baseline, unified skill, or router with selected specialist
instructions and final aggregation. The unified condition is the default. Models
remain fixed. New video-specific specialists are deferred.

The active bundle is `extraction/unified/skills_v2` by default. Set
`--skill-version v2` explicitly for an experiment, or select `v1` for the previous
skill text. The command-line argument overrides `MMMISINFO_SKILL_VERSION`.

| Condition | Instructions sent to the verifier |
|---|---|
| `baseline` | Common task and final verdict/reason format; no extracted skill |
| `unified` | Common contract plus the complete `mm-unified` core |
| `routed` | Common contract plus only selected textual/visual/cross-modal cores, then U5/U6 aggregation and stopping |

Routed execution uses two model requests: router, then a verifier that runs all
selected specialist instructions and aggregates their findings. It does not send
the complete unified skill to the routed verifier. The router can select zero to
three specialists. Specialist reports use free-form text or JSON; the code does
not check their internal structure.
Only core skill text is loaded. Development examples and provenance records stay
outside the API prompts.

## Setup

Use Python 3.10 or later. Install the project in your Python environment, using
the actual checkout path on that machine:

```sh
python3 -m pip install -e /path/to/multimodal-misinformation-detection
python3 -m mmmisinfo.video models
```

The module commands then work from any working directory. Runtime skills are
included in a regular package installation as well as an editable checkout.
No Slurm launcher is required; run the same commands in the assigned environment.
After updating an existing checkout, run `python -m pip install -e .` in its
environment to install the article extraction dependency, Trafilatura.

Set `SOCLAAS_BASE_URL` and `SOCLAAS_API_KEY` as environment variables, or copy
`.env.example` to a private file, fill in the values, and set `SOCLAAS_ENV_FILE`
to its absolute path. An editable checkout also reads its root `.env` by default.
For example:

```sh
export SOCLAAS_ENV_FILE=/absolute/path/to/private.env
```

Transcription requires the system `ffmpeg` executable on PATH. Ordered frame
processing uses OpenCV and works without ffmpeg. Search uses `SERPER_API_KEY`.
No native video API format is assumed.
SoCLaaS Qwen3-VL accepts at most four images per request. Longer frame sequences
are sent as up to four contact sheets, with frame references and times in each
sheet. All sampled frames remain present; fine text can still need a closer view.
The compute node needs network access to SoCLaaS. Dataset downloads also need
GitHub and Hugging Face; search needs access to Serper. GPUs are not required for
the current API-based inference.

## Prepare a small FakeVV subset

Relative data and result paths resolve from the current working directory. For
cluster runs, use absolute shared-storage paths for manifests, output folders,
and `--cache-dir`. Create manifests on the cluster because media paths in them
are absolute. Do not copy a manifest containing laptop media paths.

Download the annotations, then select source videos. The example keeps every
example from five selected source videos. Do not use it as a full-dataset score.

```sh
python3 -m mmmisinfo.video fetch-metadata
python3 -m mmmisinfo.video import-fakevv \
  --annotations data/video/FakeVV/raw/fakevv_test_data.json \
  --frame-root data/video/FakeVV/frames \
  --video-root data/video/FakeVV/videos \
  --max-videos 5 --output data/video/FakeVV/pilot.jsonl
python3 -m mmmisinfo.video download-media \
  --manifest data/video/FakeVV/pilot.jsonl --videos --max-new-files 45
python3 -m mmmisinfo.video prepare \
  --manifest data/video/FakeVV/pilot.jsonl \
  --output data/video/FakeVV/prepared.jsonl
```

`download-media` requests only files named in the manifest. Repeat it unchanged to
continue missing files. Omit `--video-root` and `--videos` for a released-frame-only
run. Released frame times remain unknown. Remove `--max-videos` when preparing the
full released set. The import command writes an availability audit beside the
manifest. It preserves duplicate official examples and never adds source URLs or
assistant answers to the model input.
Speech text embedded in a released prompt is kept as a separate transcript, with
no invented timestamps. `prepare --transcribe` explicitly replaces it with our ASR
output from the raw video. Use the same transcript source for every condition.

To sample raw video with known frame times, add `--sample-video --frames 8` to
`prepare`. Add `--transcribe` for cached speech text or `--read-text` for cached
visible-text extraction. Those two options make SoCLaaS calls, limited by `--rpm`
(default 2). Extraction is independent of the claim and cached by media and model.
The prepared observations are shared across evaluation conditions.

## Run the three conditions

First check local inputs without model calls:

```sh
python3 -m mmmisinfo.video run \
  --manifest data/video/FakeVV/prepared.jsonl \
  --condition routed --dry-run
```

Then run one condition at a time:

```sh
python3 -m mmmisinfo.video run \
  --manifest data/video/FakeVV/prepared.jsonl \
  --condition baseline
python3 -m mmmisinfo.video run \
  --manifest data/video/FakeVV/prepared.jsonl \
  --condition unified
python3 -m mmmisinfo.video run \
  --manifest data/video/FakeVV/prepared.jsonl \
  --condition routed
```

The default model is `qwen3-vl:32b`. Use `--model` and optional `--router-model`
to select other models. Use `--max-new-samples 2` for an initial API check.
Each command creates a run ID from the current local date and time, including
microseconds, and prints its results path under `results/video`. No output variable
is needed. To continue a run, repeat the command with `--output-dir` set to the
printed path. A failed classification is saved and the run continues. Repeating
the command retries each failed sample once, alongside unattempted samples, while
successful predictions are reused even when they disagree with the dataset decision.
Each JSONL row records an attempt; earlier failures remain available for diagnosis.
The runner refuses to mix changed inputs, media, code, skills, or model settings
in an existing condition. Use a new output folder after a method change.
Run configurations record the skill version and hashes for all five skills, so a
specialist edit also prevents resuming an incompatible run. Saved responses include
the exact router and verifier instructions for inspection.

Routing can inspect one four-frame interval when raw video and duration are
available. `--allow-search`, `--allow-asr`, and `--allow-ocr` explicitly expose
additional tools. The default budget is three requests per example; set
`--max-tools 0` for routing without tools. ASR is offered only when ffmpeg is
available and no transcript is supplied. OCR is offered when no text extraction is
supplied. Tool failures are recorded as unavailable evidence. The prompts keep
speech, visible text, and external sources separate.

`--with-search` retrieves one fixed query from the literal claim before any
condition. It works without a router and requires `SERPER_API_KEY` on a cache
miss. This differs from `--allow-search`, which lets the router formulate queries.
Keep these experiments in separate output folders.

Both search modes now read pages automatically. Each search returns up to five
results and tries unique URLs in search order until three pages are read. A failed
read does not use a successful-page slot; later results are tried, with at most
five page attempts per search.
The reader extracts article text and selects up to three passages per page using
query-word overlap. Passages are exact excerpts with source references and character
offsets, each limited to 1,200 characters. If no query words match, opening context
is returned with a zero match count. This ranking does not determine factual truth.
The model receives passage text, source URLs, page titles and dates when available,
and the original search snippets. It can cite references such as
`fixed-search-source1-p1` or `tool1-source1-p1`.

Page reading adds ordinary HTTP GET requests, with no additional model calls or
API key. `--max-tools` counts router requests; each search request includes its
page reads. `--with-search` includes page reading even with `--max-tools 0`.
The reader accepts public HTTP(S) HTML or plain-text pages, checks redirects, and
limits each response to 12 MB with a 15-second socket timeout. This accommodates
large HTML wrappers while keeping model passages short. PDFs, browser-only
pages, and blocked requests can fail. Failed or unread pages remain explicitly
marked; only their search snippets remain available. A failed read is not evidence
that a claim is false. Reverse-image search remains separate future work.

Successful pages are cached by URL and extractor settings under `--cache-dir/pages`.
The cache saves the downloaded body, complete extracted article text, final URL,
fetch time, HTTP status, and extractor version. Query-specific passages are selected
from that saved text on each use. The cache also records downloaded byte counts
and whether the saved body is complete. Failed reads are saved for inspection and retried
on the next request. `tool_traces[].pages` records cache paths, cache hits, and
fetch/extraction errors. `tool_observations[].sources` shows the exact passages sent
to the model. Summaries report `pages_read` and `page_errors` separately from
classification and tool errors; these counts are source appearances, including
cache hits, rather than unique network requests.

Every condition saves its configuration, full API responses, tool requests and
observations, final decision, timing, and summary. Progress accuracy and F1 use
the latest result per attempted example. A latest failed attempt counts as incorrect
until successfully retried; unattempted examples are excluded. A retry replaces
the earlier attempt in the summary, without double counting. `completed` counts
successful classifications, `pending` includes failures and unattempted examples,
and `attempts` counts all saved attempts. `full_manifest_accuracy` retains the
full-manifest denominator. `complete` is true only when every selected example has
a valid decision. Repeat with the same output directory to retry failures.

Every condition uses the same small final JSON object:

```json
{"verdict": "fake", "reason": "Frame1 shows a red square; the claim says blue."}
```

Only a `real` or `fake` verdict and a non-empty reason are required. Uncertainty
belongs in the reason. Routed replies also request a `specialist_reports` field;
its format is free and is not required for scoring. The normalized `decision`
contains only `verdict` and `reason`. The full reply, including any reports, stays
in `raw_response` and `api_responses.verifier`.

The code does not grade findings, evidence sufficiency, citations, or report
coverage. It does not change a model prediction to fit a report. Unknown skills,
unavailable tools, tool budgets, frame indices, and video intervals are still
checked before dispatch. API/format failures and tool failures are reported
separately. The exact text inputs and additional frame paths are saved for review.

Use repeated `--sample-id` options to run exact diagnostic examples. For prepared
inputs affected by the earlier parser, `repair-inputs` repairs the claim without
repeating transcription or frame extraction. It writes a new manifest and keeps
the existing observations. Malformed old claims are rejected before inference.
See [the diagnostic rerun commands](../../reports/video_extension/diagnostic_rerun.md).

## First 1,000 examples, with 1,000 reserved for later

The larger evaluation uses a fixed seed and keeps every source video's examples
together. This is a first evaluation cohort, not the first 1,000 annotation rows.
On the released data, seed 42 gives 1,000 examples from 498 videos (512 fake,
488 real). The separate remaining cohort has 1,000 examples from 499 different
videos (505 fake, 495 real). No source video appears in both cohorts.

Run the following from the cluster checkout. Keep the current model and skills
fixed while completing the first cohort. All paths can instead be absolute paths
on shared storage. The remaining cohort is only written as metadata; these commands
do not download its media, retrieve its evidence, or classify it.

Create the full metadata manifest from the existing annotations, then split it:

```bash
python -m mmmisinfo.video import-fakevv \
  --annotations data/video/FakeVV/raw/fakevv_test_data.json \
  --frame-root data/video/FakeVV/frames \
  --video-root data/video/FakeVV/videos \
  --output data/video/FakeVV/all.jsonl
python -m mmmisinfo.video split \
  --manifest data/video/FakeVV/all.jsonl \
  --first-size 1000 --seed 42 \
  --output-dir data/video/FakeVV/split_1000
```

Download and prepare only the first cohort, using the same eight sampled frames,
Whisper transcription, and visible-text extraction as the pilot:

```bash
python -m mmmisinfo.video download-media \
  --manifest data/video/FakeVV/split_1000/first.jsonl \
  --videos-only --max-new-files 1000
python -m mmmisinfo.video prepare \
  --manifest data/video/FakeVV/split_1000/first.jsonl \
  --output data/video/FakeVV/split_1000/prepared.jsonl \
  --sample-video --frames 8 --transcribe --read-text --rpm 2
```

`--videos-only` avoids downloading released frames that raw-video sampling replaces.
Repeat download or preparation commands after an interruption. Existing downloads,
sampled frames, transcripts, and OCR are reused. Preparation saves each completed
record under `prepared_checkpoints/`. A failed record is logged with its sample ID,
source video, stage, and error in `prepared.prepare_errors.jsonl`; preparation then
continues with later examples. The final manifest is published only when all 1,000
examples are ready. Failed records remain pending and are not removed from the cohort.
Repeat the same command after repair to reuse completed records and retry pending ones.

To repair missing or unreadable raw videos:

```bash
python -m mmmisinfo.video download-media \
  --manifest data/video/FakeVV/split_1000/first.jsonl \
  --videos-only --repair --max-new-files 1000
```

Add `--sample-id fakevv-00080` to target one example's video. Shared source videos
are downloaded once. A repaired file is checked before replacing the old copy;
incomplete HTTP downloads are rejected. If the downloaded source also cannot be
decoded on the node, it is reported without replacing the existing file. Missing,
empty, and unreadable video files have distinct messages. Unreadable-file messages
include the byte count and OpenCV version to help distinguish copy and decoder issues.

Retrieve and freeze search results and article passages once:

```bash
python -m mmmisinfo.video freeze-evidence \
  --manifest data/video/FakeVV/split_1000/prepared.jsonl \
  --output data/video/FakeVV/split_1000/frozen.jsonl \
  --max-new-samples 50
```

Repeat that command until `complete` is true and `completed` is 1000. It checkpoints
each example under `frozen_evidence/` and publishes `frozen.jsonl` only when all
examples are complete. A search API failure is written to
`frozen.evidence_errors.jsonl`; collection continues with later examples. Repeating
the same command retries samples without completed snapshots and reuses completed
ones. Failed searches remain pending and do not produce an empty evidence snapshot.
Existing checkpoints from the earlier collector are retained when only collection
failure handling changes; input, search, and page-reader changes are still rejected.
Page failures are recorded in the snapshot. Once a sample is frozen, its failed
page reads are also replayed unchanged across conditions. No model calls are used
to collect evidence. The collector refuses to mix changed input or reader settings.

Run all three conditions against the same frozen manifest:

```bash
for condition in baseline unified routed; do
  python -m mmmisinfo.video run \
    --manifest data/video/FakeVV/split_1000/frozen.jsonl \
    --output-dir results/video/fakevv_first1000_v2 \
    --model qwen3-vl:32b --condition "$condition" \
    --skill-version v2 --max-tools 0 --rpm 2
done
```

The runner loads frozen evidence automatically. `--with-search` is unnecessary;
when supplied, it still reuses the snapshot. `--max-tools 0` disables additional
router tools, so every condition receives identical prepared observations and
external evidence. Saved rows identify `evidence_source` as `frozen`.

This comparison needs 4,000 classification calls, about 33 hours at 2 RPM plus
request overhead. ASR and OCR preparation add up to 996 calls before cache reuse.
Use the same classification command and fixed output directory to resume across
Slurm allocations. Successful samples are skipped and failed samples are retried
once per invocation. Optional `--max-new-samples` caps attempted samples per
condition, including retries; it does not change the cohort or resume settings.
Keep the same code, manifest, model, RPM, and skill version for continuations.
Review the first cohort before preparing `remaining.jsonl` for the second phase.

## Offline checks

```sh
python3 -m unittest mmmisinfo.video.test_video mmmisinfo.video.test_batch mmmisinfo.video.test_preparation mmmisinfo.video.test_retrieval mmmisinfo.retrieval.test_pages -v
```

The checks cover input separation, source-group selection, frame order, unavailable
tools, invalid intervals, free-form reports, all three conditions, saved errors,
article extraction, page failures, passage selection, cache reuse, and resume guards.

See [the short dataset and experiment summary](../../reports/video_extension/summary.md).
