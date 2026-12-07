# Verification skill bundle v2

This version recovers named procedures from the saved TRUST-Instruct traces,
induction responses, rule ledgers, and workflow memories. It consolidates repeated
procedures and narrows rules that conflict with counterexamples. It is an editorial
revision using existing records, not a fresh model-induction run or a measured
performance improvement.

## Skills and procedures

| Skill | Reusable routines |
|---|---|
| [Unified](mm-unified/SKILL.md) | U1 claim/observation record; U2 source verification; U3 integrity; U4 claim-media relationship; U5 evidence aggregation; U6 concise decision and stop |
| [Router](mm-router/SKILL.md) | R1 material questions; R2 expert assignment; R3 combined/unavailable checks; R4 handoff |
| [Textual](mm-textual/SKILL.md) | T1 assertion-source matching; T2 retrieval noise; T3 attribution/time/scope; T4 tone/source conflict |
| [Visual](mm-visual/SKILL.md) | V1 medium/integrity/context; V2 localized cue; V3 matching original/source; V4 material effect |
| [Cross-modal](mm-cross-modal/SKILL.md) | C1 independent comparison; C2 event instance/image origin; C3 neutral action absence; C4 partial matches |

Each routine gives a trigger, ordered operations, branches, and a result or stopping
condition. Each expert has a local reference with simplified actual trace examples
and the corrections made to their original conclusions. Those examples are source
response summaries, not fresh verification of the images.

## Evidence and provenance

- [Corpus manifest](evidence/corpus_manifest.json): hashes of the inspected source
  files and record counts. All 505 locally saved representatives, 241 cached
  induction responses, four workflow memories/change logs, and available ledgers
  are read. The same rows recur across runs; they are not independent support.
- [Trace index](evidence/trace_index.json): source locations and hashes for the
  representatives, with no duplicate copy of their full text.
- [Procedure records](evidence/procedure_records.jsonl): 624 distinct structured
  records, including procedures returned under `no_change`. Distinct records can
  be wording variants of one routine; this is not a count of learned skills.
- [Observation records](evidence/observation_records.jsonl): saved per-row and
  change-log observations, retained for audit.
- [Response profiles](evidence/response_profiles.json): output termination and
  length metadata from all 97 locally saved response JSONL files at build time.
  The scan reads 26,725 saved records, including repeated attempts and old runs.
  These figures are not unique evaluation samples or new performance results.
- [Pattern provenance](pattern_provenance.json): routine-to-trace links, editorial
  extensions, and the unsafe shortcuts narrowed or rejected.
- [Historical skills](evidence/historical/source.json): Git versions before the
  short video rewrite, preserved for comparison.

Rebuild the local source inventory without API calls:

```sh
PYTHONPATH=. python3 extraction/unified/scripts/build_skill_evidence.py
```

The source traces supplied image references and textual assistant responses. They
do not independently demonstrate a reliable visual detector. Frame/interval checks
are explicit video extensions. Router policy, source-conflict handling, and concise
termination include editorial changes based on earlier diagnostic reviews.
The revised version has therefore seen diagnostic findings from those benchmarks;
evaluate any claimed generalization on a fresh, held-out set.

## Use the new version

V2 is the default runtime bundle. The old skills remain available as `v1` through
an explicit version selection. Select a bundle for image or video commands with:

```sh
export MMMISINFO_SKILL_VERSION=v2
```

Use a new output directory for a new experiment. Skill hashes change, so resumable
runners must not mix old outputs with this version. Baseline instructions are
unchanged. Unified, router-only, routed, M4FC, and video adapters read the selected
bundle. The video `run` command also accepts `--skill-version v2` or
`--skill-version v1`; this argument takes precedence over the environment setting.
Its routed worker loads only the specialist cores selected by `mm-router`, plus
U5 and U6 for aggregation and stopping. It does not load U1–U4. Existing selected
experts execute in one verifier request and attribute their findings by specialist;
they are not separate API requests. New video-specific experts remain deferred.

Only the core `SKILL.md` bodies are placed in API prompts. Reference files,
development row IDs, labels, original responses, and evidence ledgers are not
automatically inserted. A separate routed worker receives only selected expert
cores plus the aggregation and stopping routines. The one-call routed mode has all
three cores available but executes only checks selected for distinct questions.

## Length and output budget

Experts are about 525–550 words each, the router about 500, and unified about 810
after frontmatter removal. The complete one-call image routed prompt is about 2,500
words, excluding the sample and evidence. Exact current counts and file hashes
are in [bundle_manifest.json](bundle_manifest.json).

V2 requests final labels early and a total answer within 150 words in the image
adapter. Experts return decisive findings rather than separate long reports.
All five skill-format checks and 51 offline loading/adapter tests passed. The
46 existing image, M4FC, and video tests also passed with v2 selected. These are
integration checks with local test clients, not model quality measurements.

These constraints reduce requested output, but do not guarantee that a reasoning
model finishes within its completion-token limit. No live benchmark was run as
part of this revision.
