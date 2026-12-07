# M4FC 50-sample baseline and routed pilot

This package runs a small, paired test of the existing baseline prompt and routed
skills on M4FC's English verdict-prediction test set. The target is binary: `true`
or `false`. M4FC does not provide the textual, visual, and cross-modal labels used
by MMFakeBench.

The sample is balanced for diagnosis: 25 true items and 25 false items. The false
items include out-of-context, manipulated, and AI-generated examples. This is a
diagnostic subset. Its class balance does not represent the original test split.

The model receives the image, claim, and the fixed text extracted from M4FC's
released reverse-image-search URLs. The same evidence is used for both conditions.
The pipeline does not use Serper. It does not send labels or subtype fields to the
model. It saves the full API response for each call. Invalid answers and API errors
are recorded as incorrect. A saved call is terminal, so a rerun continues with
missing samples and does not repeat failed calls.

## Setup

Run these commands from the repository root:

```sh
python3 -m pip install -r mmmisinfo/benchmark/m4fc/requirements.txt
```

The public annotations and evidence URL index are stored in `data/M4FC/raw/`.
The preparation step downloads the selected images, reads released evidence pages,
and writes a frozen manifest to `results/m4fc_pilot_50/input_manifest.jsonl`.

```sh
python3 -m mmmisinfo.benchmark.m4fc prepare
```

To prepare a separate extension with 20 additional false samples, run:

```sh
python3 -m mmmisinfo.benchmark.m4fc prepare-extra-false
```

This writes `results/m4fc_pilot_50/additional_false_20.jsonl` and leaves the
original 50-sample manifest unchanged. It samples 11 out-of-context, 6 manipulated,
and 3 AI-generated items, with no overlap with the original subset.

## Model calls

Set `SOCLAAS_BASE_URL` and `SOCLAAS_API_KEY` in the repository `.env`, or export
them in the shell. Run one condition at a time. Replace the model value when you
choose the model:

```sh
PYTHONPATH=. python3 -m mmmisinfo.benchmark.m4fc run \
  --condition baseline --model qwen3-vl:32b --rpm 2 --max-retries 0

PYTHONPATH=. python3 -m mmmisinfo.benchmark.m4fc run \
  --condition routed --model qwen3-vl:32b --rpm 2 --max-retries 0
```

Each condition saves outputs under `results/m4fc_pilot_50/<model>/`. Use the same
model for the two conditions. To resume, run the same command again. Do not change
the prompt, manifest, or evidence after a run starts. Use a new output directory if
you intentionally change the model or setup.

Saved errors are terminal by default. For an explicit one-time retry of saved
errors only, use `--retry-failed-only`. This retries API errors and invalid model
outputs, appends a new attempt, and preserves the first response. It does not run
samples that have not started. A failed retry remains terminal.

To rebuild the score files:

```sh
PYTHONPATH=. python3 -m mmmisinfo.benchmark.m4fc summary \
  --output-dir results/m4fc_pilot_50/qwen3-vl_32b
```

For model calls on the additional 20 only, pass the extra manifest and a separate
output directory to each condition:

```sh
PYTHONPATH=. python3 -m mmmisinfo.benchmark.m4fc run \
  --condition baseline --model qwen3-vl:32b \
  --manifest results/m4fc_pilot_50/additional_false_20.jsonl \
  --output-dir results/m4fc_pilot_50/additional_false_20/qwen3-vl_32b

PYTHONPATH=. python3 -m mmmisinfo.benchmark.m4fc run \
  --condition routed --model qwen3-vl:32b \
  --manifest results/m4fc_pilot_50/additional_false_20.jsonl \
  --output-dir results/m4fc_pilot_50/additional_false_20/qwen3-vl_32b
```

Outputs include raw JSONL responses, status Markdown, and a binary accuracy,
macro-F1, per-class, and paired comparison summary.
