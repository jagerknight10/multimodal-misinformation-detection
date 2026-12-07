# Video misinformation code

Run the no-skill baseline, unified skill, or router with selected specialist
instructions and final aggregation. The unified condition is the default. Models
remain fixed. New video-specific specialists are deferred.

The active bundle is `extraction/unified/skills_v2` by default. Set
`--skill-version v2` explicitly for an experiment, or select `v1` for the previous
skill text. The command-line argument overrides `MMMISINFO_SKILL_VERSION`.

| Condition | Instructions sent to the verifier |
|---|---|
| `baseline` | Common task and JSON contract; no extracted skill |
| `unified` | Common contract plus the complete `mm-unified` core |
| `routed` | Common contract plus only selected textual/visual/cross-modal cores, then U5/U6 aggregation and stopping |

Routed execution uses two model requests: router, then a verifier that runs all
selected specialist instructions and aggregates their findings. It does not send
the complete unified skill to the routed verifier. Each finding must identify its
selected specialist; missing or unselected specialist findings are format errors.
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
  --output-dir results/video/fakevv_pilot --condition routed --dry-run
```

Then run one condition at a time:

```sh
python3 -m mmmisinfo.video run \
  --manifest data/video/FakeVV/prepared.jsonl \
  --output-dir results/video/fakevv_pilot --condition baseline
python3 -m mmmisinfo.video run \
  --manifest data/video/FakeVV/prepared.jsonl \
  --output-dir results/video/fakevv_pilot --condition unified
python3 -m mmmisinfo.video run \
  --manifest data/video/FakeVV/prepared.jsonl \
  --output-dir results/video/fakevv_pilot --condition routed
```

The default model is `qwen3-vl:32b`. Use `--model` and optional `--router-model`
to select other models. Use `--max-new-samples 2` for an initial API check. Run the
same command again to continue. Saved errors are terminal and count as incorrect.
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
supplied. Tool failures are recorded as unavailable evidence. A finding must cite a source
that provides its stated channel: frames cannot be cited as observed speech. Search results are
cached snippets, not full-page or reverse-image verification.

`--with-search` retrieves one fixed query from the literal claim before any
condition. It works without a router and requires `SERPER_API_KEY` on a cache
miss. This differs from `--allow-search`, which lets the router formulate queries.
Keep these experiments in separate output folders.

Every condition saves its configuration, full API responses, tool requests and
observations, final decision, timing, and summary. Progress accuracy and F1 use
completed examples only; saved errors count as incorrect and pending examples are
excluded. `full_manifest_accuracy` retains the full-manifest denominator. `complete`
indicates whether every selected example has a saved result.

Every parsed decision records `verification_status` and `forced_choice`. A binary
prediction with insufficient evidence remains `unresolved`; it is still scored
against the dataset decision. A sufficient fake decision needs a contradiction
finding, while a sufficient real decision needs a support finding. These checks
validate the stated evidence contract, not the truth of each model observation.
API/format failures and tool failures are reported separately. The exact text
inputs and additional inspection-frame paths are saved for review.

Use repeated `--sample-id` options to run exact diagnostic examples. For prepared
inputs affected by the earlier parser, `repair-inputs` repairs the claim without
repeating transcription or frame extraction. It writes a new manifest and keeps
the existing observations. Malformed old claims are rejected before inference.
See [the diagnostic rerun commands](../../reports/video_extension/diagnostic_rerun.md).

## Offline checks

```sh
python3 -m unittest mmmisinfo.video.test_video -v
```

The checks cover input separation, source-group selection, frame order, unavailable
tools, invalid intervals, evidence references, saved errors, and resume guards.

See [the short dataset and experiment summary](../../reports/video_extension/summary.md).
