# Video misinformation extension

The next experiment uses fixed models, the refined verification workflow, and
bounded tools to classify video misinformation. It starts with FakeVV and then
moves to FakeTT and FakeSV. Separate video specialists are a later step.

The next evaluation covers 1,000 FakeVV examples, with the remaining 1,000 reserved
for later evaluation. A fixed source-group split (seed 42) gives 498 videos,
512 fake examples, and 488 real examples in the first cohort. The remaining cohort
has 499 different videos, 505 fake examples, and 495 real examples. Retrieval is
frozen once before classification so all three conditions receive the same evidence,
including recorded read failures. The first comparison uses 4,000 classification
calls. Preparation and inference reuse caches or saved progress across allocations.
Preparation checkpoints completed examples, records failures by stage, and retries
pending examples after media repair. It keeps the full cohort and publishes its
prepared manifest only when every example is ready. Raw video downloads are checked
before replacing local files; targeted repair is available for unreadable copies.
Classification also continues after a failed request or invalid reply. Restarting
the same run retries failures once and skips valid predictions. Attempt history is
retained; progress and metrics use each sample's latest attempt. Valid predictions
are not retried merely because they disagree with the dataset decision.
Evidence collection records failed search requests, continues with later samples,
and retries unresolved samples on restart. Completed snapshots are preserved,
including through the collector failure-handling update.

Cluster preparation produced 976 complete examples from the selected 1,000. The
24 failed examples are accepted exclusions for this evaluation. All three modes
will use the same 976 records and frozen evidence: 97.6% preparation coverage and
3,904 classification calls. The remaining 1,000-example cohort is still reserved.

## Dataset inputs

| Dataset | What it provides | Use |
|---|---|---|
| FakeVV | English news videos with original or constructed misleading titles. The public test file has 2,000 examples from 997 source videos, eight frames per example, and dataset verdicts. Raw videos and a separate source-URL file are available. | First implementation and evaluation. |
| FakeTT | 1,991 English TikTok videos across 286 events, with descriptions, verdicts, and metadata. Access requires an application. | Test transfer to social-media misinformation. |
| FakeSV | Chinese short videos with titles, verdicts, comments, and publisher context. The binary cohort reported by Fact-R1 has 3,654 examples. A data-use agreement is required. | Test transfer across language and platform. |

The released FakeVV test file supplies frames and conversation-form annotations.
Some prompts also contain speech text, which the loader separates from the title.
This text has no segment timestamps. The file does not supply frame timestamps,
external verification evidence, or entity explanations in its record fields.
We can obtain new timestamped transcripts from raw videos. The eight released frames retain their
order, but their exact times remain unknown. A fake decision can concern a
misleading title paired with genuine footage.

The current FakeVV file contains 1,017 fake and 983 real decisions. Most source
videos occur twice; three occur four times. Keep each source video together when
selecting a subset. Preserve all official rows for the released-set score.

## Workflow and experiment

1. Load the claim and media. Keep the dataset decision outside the model input.
2. Use the released frames, or sample raw video with recorded times. Optionally
   transcribe speech and read visible text once, with cached results.
3. Compare a no-skill baseline, the v2 unified workflow, and a separate router
   followed by selected v2 specialists and aggregation on the same prepared inputs.
4. Let the router request an interval inspection, text reading, transcription, or
   search when the corresponding tool is enabled. Ask a specific question for each tool.
5. Report accuracy, fake precision/recall/F1, macro-F1, completion, errors, and raw
   responses. Compare with paper scores only after confirming the test cohort.

The refined skills remove the automatic true/false fallback, unstated claims,
repeated rules, and benchmark categories from the reusable workflow. Missing
context remains unresolved. Speech and subtitles do not independently verify
what they repeat. V2 supplies the unified, router, and existing textual, visual,
and cross-modal routines. Routed execution includes only the selected specialist
cores and the aggregation/stopping routines in one verifier request.

The code supports ordered frames, cached ASR and text reading, question-based
routing, bounded tool execution, and resumable evaluation. The gateway receives up to four ordered contact sheets to fit its image limit.
Search reads up to three result pages and supplies query-relevant quoted passages,
alongside snippets. Page snapshots, extracted text, passages, and read failures are
saved for inspection. Reverse-image search remains future work. ASR requires ffmpeg.
Native video API requests and new video specialists remain later work.

See [the command guide](../../mmmisinfo/video/README.md).

Sources: [Fact-R1](https://arxiv.org/html/2505.16836v3),
[FactGuard](https://arxiv.org/html/2602.22963v1),
[FakeVV files](https://github.com/zfr00/Fact-R1/tree/main/data_config),
[FakeVV videos](https://huggingface.co/datasets/fanrui00/FakeVV_testset_video),
[FakeTT](https://github.com/ICTMCG/FakingRecipe),
[FakeSV](https://github.com/ICTMCG/FakeSV).

## Validation

The offline checks cover the simplified response parser, article extraction,
passage selection, failed page reads, cache reuse, and passage delivery in all
three conditions. A live public article read also passed, including redirect
handling, extraction, exact passage selection, and cache replay. Both
previously rejected diagnostic replies parse without changing their predictions.
This replay checks parsing only; it makes no new model calls. An earlier live
FakeVV check completed routing, interval inspection, and classification through
SoCLaaS; that check preceded the corrections. The transcription endpoint also
accepted a one-second WAV request. These checks verify operation, not performance.
The corrected method must be rerun on the cluster samples before assessing accuracy.

The first cluster retrieval run rejected a CNN page because its HTML exceeded
the original 2 MB cap. A direct read found about 5.9 MB of HTML but only about
5,500 characters of article text. The response cap is now 12 MB; passage limits
are unchanged. Failed pages no longer consume one of the three successful-page
slots, and retrieval tries at most five search results. HTTP failures remain visible.

V2 is now the default skill bundle, with an explicit `--skill-version` override.
The unified condition is the default. Fixed claim retrieval is available to
every condition, independently of routing. All three conditions use a final JSON
object with `verdict` and `reason`. Routed specialist reports have no fixed internal
schema. The code keeps raw replies and does not grade report fields or change
predictions. Tool availability, budgets, and media bounds remain checked.
Progress scores exclude unattempted examples. See [the exact diagnostic rerun](diagnostic_rerun.md).
The current 10-example cluster pilot completed with no inference errors: all three
conditions scored 7/10 with macro-F1 about 0.697. Baseline and unified predictions
matched; routed exchanged one correct and one incorrect prediction. These pilot
results are separate from the fixed 1,000-example evaluation.
