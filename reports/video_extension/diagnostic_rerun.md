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
    --output-dir "${VIDEO_RESULTS}_diagnostic_v2_no_tools" \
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

## Check whether external evidence resolves the factual question

Set a real `SERPER_API_KEY` in the existing private environment file, then run:

```bash
python -m mmmisinfo.video run \
  --manifest "$VIDEO_DATA/prepared_fixed.jsonl" \
  --sample-id fakevv-00516 --sample-id fakevv-00517 \
  --output-dir "${VIDEO_RESULTS}_diagnostic_v2_search" \
  --cache-dir "$VIDEO_CACHE" \
  --condition unified --skill-version v2 --with-search --rpm 2
```

This performs one cached search query per claim without a routing model. It is a
separate experiment with additional evidence. It does not isolate a prompting
change by itself. Search provides source snippets, not complete source articles.

## Read the results

The summaries report accuracy and F1 on completed examples. Saved API or format
failures count as incorrect; pending examples do not. `full_manifest_accuracy`
shows the older denominator explicitly. `unresolved_decisions` counts predictions
that remain forced choices; they still count toward classification accuracy.

A sufficient fake decision must include a contradiction finding. A sufficient
real decision must include support. An insufficient decision must state what is
unresolved. The validator checks consistency and evidence references; it cannot
prove a source is relevant or a model observation is correct. Empty search results
and absent speech cannot be cited as positive evidence.

The new responses retain exact text inputs, tool observations, extra frame paths,
and raw API responses for case review. A visual-only tool request must state a
visual evidence need. An external fact must use search when available or remain
unresolved. These changes do not guarantee a correct binary prediction.
