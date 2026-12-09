# Rerun the two video diagnostic examples

The diagnostic uses the same two examples, `fakevv-00516` and `fakevv-00517`, from
the existing cluster manifest. Keep the original inputs and responses. Update the
cluster checkout to include the corrections before running these commands. No
Slurm launcher is needed; use the current compute allocation and environment.
Install the new page-reader dependency in the active environment:

```bash
python -m pip install -e .
```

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
    --cache-dir "$VIDEO_CACHE" \
    --condition "$condition" --skill-version v2 --max-tools 0 --rpm 2
done
```

There are exactly two selected examples in each condition, so the final score has
a denominator of two. Routing remains an optional comparison. All conditions use
the same existing prepared media, ASR, and visible text. Extra tools are disabled
for this comparison. Routed execution loads only the selected v2 specialist cores
plus aggregation, while unified execution loads the full unified core. To test
additional frame inspection, remove `--max-tools 0`. Each command generates a run
ID from the current local date and time and prints the results path. To continue
a run, pass that path as `--output-dir`. Failed classifications are retried once
when the command is repeated; successful samples are skipped. A code or method
change still requires a separate output directory.

## Check whether external evidence resolves the factual question

Set a real `SERPER_API_KEY` in the existing private environment file, then run:

```bash
for condition in baseline unified routed; do
  python -m mmmisinfo.video run \
    --manifest "$VIDEO_DATA/prepared_fixed.jsonl" \
    --sample-id fakevv-00516 --sample-id fakevv-00517 \
    --cache-dir "$VIDEO_CACHE" \
    --condition "$condition" --skill-version v2 --with-search --max-tools 0 --rpm 2
done
```

This performs one cached search query per claim, reads up to three unique result
pages, and passes extracted passages to each condition. The zero router-tool budget
keeps additional router requests disabled; the fixed search still reads pages.
Shared cached search results and successful page snapshots are reused across modes.
Failed reads can be retried and are reported as `page_errors`.
Within each search, a failed page read also allows a later result to be tried.
The reader stops after three successful unique pages or five attempts.

To run the full routed workflow with targeted queries and additional tools:

```bash
python -m mmmisinfo.video run \
  --manifest "$VIDEO_DATA/prepared_fixed.jsonl" \
  --sample-id fakevv-00516 --sample-id fakevv-00517 \
  --cache-dir "$VIDEO_CACHE" \
  --condition routed --skill-version v2 --allow-search --rpm 2
```

The default budget is three router tool requests. Each requested search includes
page reading. This is a separate experiment because the router controls retrieval.

## Read the results

The summaries report accuracy and F1 from the latest result for each attempted
example. A latest API or format failure counts as incorrect until successfully
retried; unattempted examples are excluded. `completed` counts valid decisions,
and `pending` includes failed and unattempted examples. `full_manifest_accuracy`
uses all selected examples. Attempt history remains in the JSONL file.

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

For retrieval diagnosis, inspect `tool_observations[].sources`: `read_status`,
`passages`, `final_url`, and any `error` or `error_stage`. `tool_traces[].pages`
provides the full article cache path and downloaded body path. A page read can fail
while classification still completes; check `pages_read` and `page_errors` as well
as `errors` and `tool_errors`.
