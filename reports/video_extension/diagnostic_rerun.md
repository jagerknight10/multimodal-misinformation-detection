# Rerun the two video diagnostic examples

The diagnostic uses the same two examples, `fakevv-00516` and `fakevv-00517`, from
the existing cluster manifest. Keep the original inputs and responses. Update the
cluster checkout to include the corrections before running these commands. No
Slurm launcher is needed; use the current compute allocation and environment.

## Repair the prepared inputs

```bash
python -m mmmisinfo.video repair-inputs \
  --manifest "$VIDEO_DATA/prepared.jsonl" \
  --annotations "$VIDEO_DATA/raw/fakevv_test_data.json" \
  --output "$VIDEO_DATA/prepared_fixed.jsonl"
```

This corrects the title field from the released annotations. It preserves the
sample IDs, expected decisions, video paths, frames, timestamps, ASR text, and
visible-text extraction. It does not call SoCLaaS or replace existing inputs.
The command refuses mismatched source videos or dataset decisions.

## Compare the conditions without search

```bash
for condition in baseline unified routed; do
  python -m mmmisinfo.video run \
    --manifest "$VIDEO_DATA/prepared_fixed.jsonl" \
    --sample-id fakevv-00516 --sample-id fakevv-00517 \
    --output-dir "${VIDEO_RESULTS}_diagnostic_v2_simple_no_tools" \
    --cache-dir "$VIDEO_CACHE" \
    --condition "$condition" --skill-version v2 --max-tools 0 --rpm 2
done
```

There are exactly two selected examples in each condition, so the final score has
a denominator of two. Routing remains an optional comparison. All conditions use
the same existing prepared media, ASR, and visible text. Extra tools are disabled
for this comparison. Routed execution loads only the selected v2 specialist cores
plus aggregation, while unified execution loads the full unified core. To test
additional frame inspection, remove `--max-tools 0` and use a new output folder.
Use this new folder even if the previous run saved only format errors. Saved
failures in an old run are not retried.

## Check whether external evidence resolves the factual question

Set a real `SERPER_API_KEY` in the existing private environment file, then run:

```bash
python -m mmmisinfo.video run \
  --manifest "$VIDEO_DATA/prepared_fixed.jsonl" \
  --sample-id fakevv-00516 --sample-id fakevv-00517 \
  --output-dir "${VIDEO_RESULTS}_diagnostic_v2_simple_search" \
  --cache-dir "$VIDEO_CACHE" \
  --condition unified --skill-version v2 --with-search --rpm 2
```

This performs one cached search query per claim without a routing model. It is a
separate experiment with additional evidence. It does not isolate a prompting
change by itself. Search provides source snippets, not complete source articles.

## Read the results

The summaries report accuracy and F1 on completed examples. Saved API or format
failures count as incorrect; pending examples do not. `full_manifest_accuracy`
shows the older denominator explicitly.

All three conditions return a small JSON object with `verdict` (`real` or `fake`)
and `reason`. The reason must state important evidence limits. Routed replies also
request short specialist reports, with no fixed internal structure. Reports do
not need status enums, sufficiency fields, or evidence-channel fields to be scored.
The parser reads the final verdict and reason without changing the prediction.

Each result keeps the exact prompts, instructions, tool observations, additional
frame paths, and raw API replies. Read `decision` for the scored prediction and
`raw_response` for the full verifier reply. Read `route` and `api_responses.router`
for the router choice and original reply. Per-finding format checks are removed;
invalid final verdicts or missing reasons still produce an error. This change
does not establish classification accuracy.
