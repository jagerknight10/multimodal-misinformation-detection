# MMFakeBench three-condition evaluation

## Serper evidence: 9B versus 32B skill comparison

### Ten-case routed-skill ablation

Prepare five routed improvements and five routed regressions, then run two
counterfactual conditions on Qwen3-VL-32B:

```bash
PYTHONPATH=. python3 -m mmmisinfo.benchmark.ablation_study --phase prepare
PYTHONPATH=. python3 -m mmmisinfo.benchmark.ablation_study --phase all
```

The two new conditions remove retrieved evidence or bypass routing with a
forced minimal specialist route. The run makes 20 resumable calls and stores
the complete responses in `results/serper_skill_scaling/ablation_10/`.

Once `data/evidence/serper_full/evidence.jsonl` contains all 1,000 rows, run
these commands **from the repository root**, sequentially. Each model runs
baseline, unified, and routed prompts on the same frozen Serper evidence.
The four-sample smoke phase is reused by the full run, not repeated.

```bash
python3 -u -m mmmisinfo.benchmark.serper_experiment --model qwen3.5:9b --phase all
python3 -u -m mmmisinfo.benchmark.serper_experiment --model qwen3-vl:32b --phase all
python3 -m mmmisinfo.benchmark.serper_compare
```

Rerun the interrupted model command unchanged to resume. Output and live status
are under `results/serper_skill_scaling/{qwen3_5_9b,qwen3_vl_32b}/`.
Each condition JSONL retains the raw model/API response, parsed labels, timing,
usage, and errors. Unparseable model outputs count as separate format failures;
they are not silently retried. The comparison reports each model's skill gain
against its own baseline on matched rows, plus the difference in skill gain
between models. Because these checkpoints differ in more than parameter count,
this comparison cannot isolate a causal scaling effect.

Generate the complete offline analysis and figures after all six runs finish:

```bash
python3 -m mmmisinfo.benchmark.analyze_serper_scaling
```

The report, machine-readable metrics, audited qualitative cases, and PNG/SVG
figures are written to `results/serper_skill_scaling/analysis/`.

## Balanced pilot for another model family

Run a resumable 120-sample pilot with 30 Real, 30 textual, 30 visual, and 30
cross-modal examples. The four-sample smoke rows are reused in the full pilot,
so the three conditions require 360 calls in total rather than 372.

```bash
python3 -u -m mmmisinfo.benchmark.serper_model_pilot \
  --model gemma4:26b --run-name gemma4_26b_balanced120 \
  --phase all --sample-count 120 \
  --rpm 3 --concurrency 1
```

Outputs and live status are stored under
`results/serper_model_pilots/gemma4_26b_balanced120/`. Rerun the same command
to resume.

This pipeline evaluates the same vision-language model under three conditions:

1. `baseline`: image + caption + fixed TRUST-VL evidence.
2. `unified`: the same inputs + the unified TRUST-VL skill.
3. `routed`: the same inputs + one internal router and three specialist workflows.

The routed condition remains one API request per sample. Its system instructions
contain the router and the three specialists. Within the response, the model states
which checks it selected, reports a finding for each, and applies the aggregation and
cross-modal tie-break rules. It reports the route in `Selected skills:` for audit.

### Routing refinement diagnostics

The first routing revision retested 24 earlier Qwen3-VL-32B cross-modal errors, with
eight samples each whose ground-truth class was Real, textual, or visual. Its inputs
and raw outputs are stored in
`results/serper_skill_scaling/routing_refinement_24/`.

Revision 2 uses the same cases and frozen evidence. It compares its outputs with
revision 1, baseline, and the original routed run. Run or resume it with:

```bash
python3 -u -m mmmisinfo.benchmark.routing_diagnostic --phase all
```

The default output folder is
`results/serper_skill_scaling/routing_refinement_24_v2/`. This selected error subset
is for diagnosis and does not estimate performance on the full benchmark.

There are no live web-search calls during evaluation. The released
[TRUST-VL evidence manifest](https://github.com/YanZehong/TRUST-VL/blob/main/data/eval/MMFakeBench_1000.jsonl)
is loaded once. Direct evidence is capped at 10 items and inverse evidence at 10 items.
The `turns` field is excluded so training instructions are not leaked into evaluation.

## Data layout

Obtain the gated validation archive and annotation from the
[MMFakeBench dataset page](https://huggingface.co/datasets/liuxuannan/MMFakeBench),
then arrange the images as:

```text
data/MMFakeBench_val/
├── real/
├── fake/
└── source/MMFakeBench_val.json
```

The runner joins evidence to validation images by exact caption text. The current
released evidence file has 8 visual records without an exact caption match; these are
excluded and recorded in `run_config.json`, leaving 992 aligned records.

## Configuration

Put the Gemini credentials and selected model in the root `.env`:

```bash
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3.7-flash
```

The canonical runners default to `--provider gemini`. `--provider soclaas` remains
available only for reproducing the historical Qwen setup.

## Commands

Run the ten offline tests (these use a fake client and make no API calls):

```bash
python3 -m unittest mmmisinfo.benchmark.test_pipeline -v
```

Run the 12-call smoke test (4 stratified records × 3 conditions):

```bash
python3 -m mmmisinfo.benchmark.smoke_test \
  --evidence data/evidence/MMFakeBench_1000.jsonl \
  --annotations data/MMFakeBench_val/source/MMFakeBench_val.json \
  --image-root data/MMFakeBench_val \
  --output-dir results/strong_model_smoke \
  --rpm 10 --timeout 240 --temperature 0 --max-output-tokens 1200
```

After selecting the stronger model, run the full aligned validation
(992 × 3 = 2,976 calls):

```bash
python3 -m mmmisinfo.benchmark.run_three \
  --evidence data/evidence/MMFakeBench_1000.jsonl \
  --annotations data/MMFakeBench_val/source/MMFakeBench_val.json \
  --image-root data/MMFakeBench_val \
  --output-dir results/strong_model_full_992 \
  --smoke-config results/strong_model_smoke/run_config.json \
  --selection first --concurrency 3 --rpm 10 \
  --timeout 240 --max-retries 1 --temperature 0 --max-output-tokens 1200
```

Each condition writes checkpointed JSONL results immediately. The runner records the
caption, local image path, original evidence path, evidence hash, raw response,
parsed labels, selected specialists, prompt/skill hashes, usage, call start time in
SGT, duration, and errors. The full runner first verifies that the four-sample smoke
run completed successfully with the same model, settings, evidence, and canonical
skill files. A call is bounded
below five minutes; if one exceeds five minutes, new API calls are stopped. Live
status is written to `results/mmfakebench_status.md`.

Reparse saved responses after parser changes without making API calls:

```bash
python3 -m mmmisinfo.benchmark.reparse \
  results/strong_model_full_992/baseline.jsonl results/strong_model_full_992/baseline_reparsed.jsonl
python3 -m mmmisinfo.benchmark.reparse \
  results/strong_model_full_992/unified.jsonl results/strong_model_full_992/unified_reparsed.jsonl
python3 -m mmmisinfo.benchmark.reparse \
  results/strong_model_full_992/routed.jsonl results/strong_model_full_992/routed_reparsed.jsonl
```

Compare matched outputs:

```bash
python3 -m mmmisinfo.benchmark.compare_three \
  results/strong_model_full_992/baseline_reparsed.jsonl \
  results/strong_model_full_992/unified_reparsed.jsonl \
  results/strong_model_full_992/routed_reparsed.jsonl \
  --output results/strong_model_full_992/comparison_reparsed.json
```

Create a row-by-row side-by-side summary, including all three raw responses and the
routed skill selection:

```bash
python3 -m mmmisinfo.benchmark.summarize_three \
  results/strong_model_full_992/baseline_reparsed.jsonl \
  results/strong_model_full_992/unified_reparsed.jsonl \
  results/strong_model_full_992/routed_reparsed.jsonl \
  results/strong_model_full_992/side_by_side_summary.json
```

The comparison reports binary accuracy and macro-F1, four-way accuracy and macro-F1,
confusion matrices, each ground-truth distortion slice, real-versus-distortion binary
cohorts, paired improvements/regressions, and routing-selection statistics.
The side-by-side summary also indexes representative improvements, regressions,
all-correct/all-wrong cases, and routed outputs that omitted a skill selection.

## Historical two-condition run

The earlier Qwen3-VL-32B run produced 992 rows per condition, 1,984 successful API calls, and
zero API errors. Two skill responses were truncated before producing parseable labels;
final paired metrics therefore use the same 990 complete samples:

| Metric | Baseline | Skill | Change |
|---|---:|---:|---:|
| Binary accuracy | 75.86% | 76.26% | +0.40 pp |
| Binary macro-F1 | 0.719 | 0.656 | -0.063 |
| Four-way accuracy | 51.31% | 51.41% | +0.10 pp |
| Four-way macro-F1 | 0.456 | 0.519 | +0.063 |

These are benchmark results, not conclusions about general model quality. Inspect
class-wise metrics and raw responses before interpreting the effect of the skill.
