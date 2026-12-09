# Multimodal misinformation verification

This project tests whether fixed multimodal models can classify misinformation
with reusable verification skills and tools.

The completed image experiments use MMFakeBench and M4FC. The video extension
starts with FakeVV, followed by FakeTT and FakeSV. No task-specific model training
is used in the video pipeline.

- [Video dataset and experiment summary](reports/video_extension/summary.md)
- [Video setup and commands](mmmisinfo/video/README.md)
- [Skill refinement and observed failures](reports/video_extension/skill_refinement.md)
- [Image benchmark commands](mmmisinfo/benchmark/README.md)
- [Evidence retrieval](mmmisinfo/retrieval/README.md)

## Skills

The [v2 skill bundle](extraction/unified/skills_v2/README.md) restores named
verification routines, conditional branches, worked trace references, and
provenance. It is the default runtime bundle. Video commands can select it
explicitly with `--skill-version v2`; the previous skills remain available with
`--skill-version v1` or `MMMISINFO_SKILL_VERSION=v1`. Use a new result directory.

The original workflow induction used TRUST-Instruct only. Its code, working files,
and provenance artifacts are under [extraction/unified](extraction/unified/README.md).
The final unified workflow and existing router/specialists have since been refined
using completed MMFakeBench and M4FC experiments. These runtime refinements are
separate from the original dataset-only induction.

The video runner supports no-skill baseline, unified, and routed-specialist
conditions. The routed worker receives only selected specialist cores plus the
aggregation routines. New video-specific specialists are deferred. The runtime
prompts do not use a fixed true or false fallback when evidence is missing.

## Checks

```sh
python3 -m unittest mmmisinfo.video.test_video mmmisinfo.video.test_batch mmmisinfo.video.test_preparation mmmisinfo.video.test_retrieval mmmisinfo.retrieval.test_pages mmmisinfo.benchmark.test_skill_v2 mmmisinfo.benchmark.test_pipeline mmmisinfo.benchmark.test_serper_experiment mmmisinfo.benchmark.m4fc.test_m4fc_pilot mmmisinfo.retrieval.test_serper -v
```
