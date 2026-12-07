import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path


CONDITIONS = ("baseline", "unified", "routed")
SPECIALIST_SKILLS = (
    "Check_textual_factuality",
    "Check_visual_manipulation",
    "Check_cross_modal_consistency",
)
ROOT = Path(__file__).parents[2]
CANONICAL_SKILL_FILES = {
    "unified": ROOT / "skills/trust-vl-multimodal-misinformation/SKILL.md",
    "evidence_adjudication": (
        ROOT / "skills/trust-vl-multimodal-misinformation/references/evidence-retrieval.md"),
    "router": ROOT / "skills/route-multimodal-misinformation/SKILL.md",
    "textual": ROOT / "skills/check-textual-factuality/SKILL.md",
    "visual": ROOT / "skills/check-visual-manipulation/SKILL.md",
    "cross_modal": ROOT / "skills/check-cross-modal-consistency/SKILL.md",
}

FALLBACK_SKILL_FILES = {
    "evidence_adjudication": ROOT / "extraction/unified/artifacts/final_unified_skill.md",
    "unified": ROOT / "extraction/unified/artifacts/final_unified_skill.md",
    "router": ROOT / "extraction/unified/artifacts/specialists/router/SKILL.md",
    "textual": ROOT / "extraction/unified/artifacts/specialists/textual/SKILL.md",
    "visual": ROOT / "extraction/unified/artifacts/specialists/visual/SKILL.md",
    "cross_modal": ROOT / "extraction/unified/artifacts/specialists/cross_modal/SKILL.md",
}

V2_SKILL_ROOT = ROOT / "extraction/unified/skills_v2"
V2_SKILL_FILES = {
    name: V2_SKILL_ROOT / folder / "SKILL.md"
    for name, folder in {
        "unified": "mm-unified", "evidence_adjudication": "mm-unified",
        "router": "mm-router", "textual": "mm-textual",
        "visual": "mm-visual", "cross_modal": "mm-cross-modal",
    }.items()
}


def _skill_version():
    version = os.environ.get("MMMISINFO_SKILL_VERSION", "v2")
    if version not in {"v1", "v2"}:
        raise ValueError("MMMISINFO_SKILL_VERSION must be v1 or v2")
    return version


@contextmanager
def use_skill_version(version=None):
    """Pin one bundle for a run and restore the caller's environment afterwards."""
    selected = version if version is not None else _skill_version()
    if selected not in {"v1", "v2"}:
        raise ValueError("MMMISINFO_SKILL_VERSION must be v1 or v2")
    previous = os.environ.get("MMMISINFO_SKILL_VERSION")
    os.environ["MMMISINFO_SKILL_VERSION"] = selected
    try:
        yield selected
    finally:
        if previous is None:
            os.environ.pop("MMMISINFO_SKILL_VERSION", None)
        else:
            os.environ["MMMISINFO_SKILL_VERSION"] = previous


def aggregation_instructions():
    """Use the selected bundle's aggregation, without its full verification workflow."""
    if _skill_version() == "v2":
        unified = _read_skill("unified")
        if "## U5." not in unified:
            raise ValueError("The v2 unified skill has no U5 aggregation routine")
        return "## U5." + unified.split("## U5.", 1)[1]
    return """Combine only the selected specialists' findings. Preserve which assertion
each finding settles. Do not count repeated sources or specialist agreement as
independent evidence. Require a specific material contradiction for an evidence-
based rejection, and specific support for confirmation. Keep unresolved assertions
explicit. Follow the caller's decision schema and do not apply an automatic verdict
when evidence is absent. Return a concise decision and stop."""


BASELINE_INSTRUCTIONS = """You are evaluating a multimodal misinformation benchmark.
Use the supplied news caption, image, and pre-retrieved evidence. The evidence block
contains direct text-led evidence and inverse image-led evidence. Analyze the caption
and image independently, then assess textual veracity, visual veracity, and whether
the image depicts the specific event claimed. Do not claim to have searched or cite
sources that are not present in the evidence block.

Return a brief, evidence-grounded justification. End with exactly one judgment line
and one class line in this format, using one allowed value on each line:
Judgement: Real
Class: real

Allowed classes: real, textual_veracity_distortion, visual_veracity_distortion,
cross_modal_consistency_distortion.

Use specific evidence for the decision. If the supplied inputs do not settle the
task, choose the best-supported binary option and state the unresolved point.
Missing corroboration and missing contradiction prove neither option.
Include an Uncertainty line in the rationale, even when the value is none."""


def evidence_block(record):
    direct = record.get("direct_evidence", [])
    inverse = record.get("inverse_evidence", [])
    lines = [
        "PRE-RETRIEVED EVIDENCE (provided by the evaluation runner; do not perform live search):",
        "DIRECT TEXT-LED EVIDENCE:",
    ]
    lines.extend(f"{i}. {item}" for i, item in enumerate(direct, 1))
    if not direct:
        lines.append("(none supplied)")
    lines.append("INVERSE IMAGE-LED EVIDENCE:")
    lines.extend(f"{i}. {item}" for i, item in enumerate(inverse, 1))
    if not inverse:
        lines.append("(none supplied)")
    return "\n".join(lines)


def user_prompt(record):
    return f"News caption:\n{record['text']}\n\n{evidence_block(record)}"


def _read_skill(name):
    path = _skill_path(name)
    text = path.read_text(encoding="utf-8")
    if text.startswith("---\n"):
        text = text.split("---\n", 2)[-1].lstrip()
    return text


def _skill_path(name):
    if _skill_version() == "v2":
        return V2_SKILL_FILES[name]
    path = CANONICAL_SKILL_FILES[name]
    if not path.exists() and name in FALLBACK_SKILL_FILES:
        path = FALLBACK_SKILL_FILES[name]
    return path


def _benchmark_evidence_rules():
    path = CANONICAL_SKILL_FILES["evidence_adjudication"]
    if _skill_version() == "v2" or not path.exists():
        return """## Evidence adjudication
Use only the fixed evidence supplied by the runner. Assess each source by what it establishes, rather than by its retrieval channel.
Keep claim truth separate from media origin. Filter irrelevant items before
aggregation. Missing evidence proves neither truth nor falsehood. Speech,
screenshots, and copied posts are not independent corroboration. Record support,
contradiction, and uncertainty separately."""
    text = _read_skill("evidence_adjudication")
    marker = "## Evidence adjudication"
    return marker + text.split(marker, 1)[1]


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def skill_bundle_manifest():
    file_hashes = {
        name: _sha256(_skill_path(name).read_text(encoding="utf-8"))
        for name in CANONICAL_SKILL_FILES
    }
    encoded = json.dumps(file_hashes, sort_keys=True, separators=(",", ":"))
    return {
        "bundle_hash": _sha256(encoded),
        "files": {name: str(_skill_path(name).relative_to(ROOT))
                  for name in CANONICAL_SKILL_FILES},
        "file_hashes": file_hashes,
    }


def unified_skill_instructions():
    return "\n\n".join([
        _read_skill("unified"),
        "EVIDENCE ADJUDICATION RULES:\n" + _benchmark_evidence_rules(),
        """EVALUATION-MODE CONSTRAINTS:
The runner has already supplied the fixed direct and inverse evidence. Do not execute web search or reverse-image tools in this call and never imply that a search occurred.
Apply the workflow only to the supplied item. Keep unverified evidence distinct from
contradiction, use the causal primary-class rules, and finish with the required
benchmark judgment and primary class lines. Even if the skill's internal
assessment is inconclusive, require positive evidence for Fake. When inputs do not settle the task, choose the best-supported binary option
and state the unresolved uncertainty. Do not use an automatic Real or Fake fallback.
Return only these four fields, in this order. Put the labels first and do not
repeat them. Keep Reason to one to three short sentences and Uncertainty to one
short sentence or `none`. Do not add a long step-by-step report, JSON, or Markdown.

Judgement: Real|Fake
Class: real|textual_veracity_distortion|visual_veracity_distortion|cross_modal_consistency_distortion
Reason: concise basis tied to supplied evidence or a visible cue
Uncertainty: concise unresolved point, or none""",
    ])


def skill_instructions():
    """Backward-compatible name for the unified TRUST-VL prompt."""
    return unified_skill_instructions()


def routed_skill_instructions():
    if _skill_version() == "v2":
        return _v2_execution_instructions()
    specialist_files = {
        "Check_textual_factuality": "textual",
        "Check_visual_manipulation": "visual",
        "Check_cross_modal_consistency": "cross_modal",
    }
    sections = [
        "ROUTING WORKFLOW:\n" + _read_skill("router"),
        "SHARED EVIDENCE ADJUDICATION RULES:\n" + _benchmark_evidence_rules(),
    ]
    for name in SPECIALIST_SKILLS:
        sections.append(f"SPECIALIST WORKFLOW — {name}:\n" +
                        _read_skill(specialist_files[name]))
    sections.append("""ROUTED FINDINGS AND FINAL AGGREGATION:
Complete the response in this order:

1. ROUTE: Report the initial visual-screen result (`cue found`, `no clear cue`, or
   `uncertain`). List the selected specialists and one specific verification question
   for each. The image and caption being present is not, by itself, a reason to select
   all three. Route each distinct question to the relevant specialist and preserve
   uncertainty when the route is unclear.
2. FINDINGS: Run each selected workflow. For each, report `supports`, `contradicts`,
   `insufficient`, or `uncertain`, followed by the specific visual detail or
   evidence. Do not give findings for a specialist that was not selected.
3. AGGREGATION: Decide the binary judgement from positive evidence. Then choose the
   primary distortion class that best explains the demonstrated falsehood.

Apply these class rules:
- Textual: a relevant source gives a specific fact that conflicts with a factual
  caption claim. Topic overlap or a claim's absence from search results is insufficient.
- Visual: the image itself has a specific, visible cue of editing or synthesis. Name
  the cue. Surreal content alone does not prove an altered image.
- Cross-modal: a specific, literal caption element conflicts with an exact image
  detail or with evidence that identifies this image as a different event or source.
- Missing identifiers, missing provenance, irrelevant evidence, unshown actions,
  inferred motives, and uncertainty are not contradictions. Do not use them alone to
  predict Fake or cross-modal distortion.
- Tie-break: if textual or visual evidence independently establishes a distortion,
  choose that class over a cross-modal finding that is secondary, inferred, or based
  on missing provenance. Choose cross-modal when the specific image-caption conflict
  is the primary supported cause. If text and visual findings both establish a
  distortion, state which one is the primary cause and why.
- Make each contradiction auditable: state the exact claim and the exact conflicting
  source fact or visible cue. If no selected specialist establishes a contradiction,
  do not predict Fake solely because a claim is unverified or a finding is insufficient.
- When available findings do not settle the task, choose the best-supported
  binary option and state the unresolved point. Missing evidence alone proves
  neither option. Do not apply an automatic Real or Fake fallback.
- Do not count multiple specialists agreeing as multiple pieces of evidence.

BENCHMARK EXECUTION CONSTRAINTS:
The runner has already supplied the fixed direct and inverse evidence. Do not execute
web search, reverse-image search, or any other retrieval tool, and never imply that a
search occurred unless the supplied evidence says so. Routing is an internal step:
do not return a routing plan alone. After selecting one or more specialists, execute
each selected specialist workflow, aggregate its findings, and produce the final
judgement in this same response. Do not repeat the routing decision or evidence list.

Keep the explanation concise: do not repeat the evidence list and keep the analysis
under 500 words so the required output contract is reached within the model's output
budget. If space is limited, prioritize the visual screen, specialist findings, and
final labels. Include an Uncertainty line in the rationale, even when the value is
none.

Follow this output contract. The final three non-empty lines must be exactly:
Selected skills: <comma-separated exact specialist identifiers>
Judgement: <Real or Fake>
Class: <real, textual_veracity_distortion, visual_veracity_distortion, or cross_modal_consistency_distortion>""")
    return "\n\n".join(sections)


def router_only_instructions():
    """Instructions for a separate model that selects checks but gives no verdict."""
    return "\n\n".join([
        "ROUTING WORKFLOW:\n" + _read_skill("router"),
        "SHARED EVIDENCE ADJUDICATION RULES:\n" + _benchmark_evidence_rules(),
        """ROUTER-ONLY OUTPUT CONTRACT:
You are only selecting specialist checks. Do not judge Real/Fake, assign a
distortion class, or claim that a specialist has confirmed a finding. Use the image,
caption, and supplied evidence to identify which checks can help. Return one JSON
object only, with these keys:
{
  "visual_screen": "cue_found | no_clear_cue | uncertain",
  "visual_cue": "short visible cue or reason no cue was found",
  "selected_skills": ["exact specialist identifiers"],
  "route_reasons": {"exact specialist identifier": "question this check will answer"},
  "unresolved_questions": ["question that available inputs cannot settle"]
}
Use only these identifiers: Check_textual_factuality, Check_visual_manipulation,
Check_cross_modal_consistency. Select a check based on its verification role, not on
which decision you expect. Do not use cross-modal as a default. No tools are
available in this fixed-evidence run. An empty selection is valid with an unresolved
question; do not invent a check or a tool result. Keep the JSON concise.""",
    ])


def routed_executor_instructions(selected_skills, router_result, router_model):
    """Build a worker prompt that includes only the skills selected by another model."""
    if _skill_version() == "v2":
        return _v2_execution_instructions(selected_skills, router_result, router_model)
    specialist_files = {
        "Check_textual_factuality": "textual",
        "Check_visual_manipulation": "visual",
        "Check_cross_modal_consistency": "cross_modal",
    }
    selected = [name for name in SPECIALIST_SKILLS if name in selected_skills]
    sections = [
        "SHARED EVIDENCE ADJUDICATION RULES:\n" + _benchmark_evidence_rules(),
        f"ROUTE FROM {router_model}:\n" + json.dumps(router_result, ensure_ascii=False),
        "EXECUTE ONLY THE SELECTED SPECIALIST WORKFLOWS:",
    ]
    for name in selected:
        sections.append(f"SPECIALIST WORKFLOW — {name}:\n" +
                        _read_skill(specialist_files[name]))
    sections.append("""SPECIALIST FINDINGS AND FINAL AGGREGATION:
Do not change the route from the routing model. Do not run or report findings for a
specialist that is not listed in the route. For each selected specialist, report
`supports`, `contradicts`, `insufficient`, or `uncertain`, and cite the exact evidence
or visual observation. A claim that is not confirmed is not automatically false.

Apply these class rules:
- Textual: a relevant source gives a specific fact that conflicts with a factual
  caption claim. Topic overlap or absence from search results is insufficient.
- Visual: the image itself has a specific, visible cue of editing or synthesis. Name
  the cue. Surreal content alone does not prove image alteration.
- Cross-modal: a specific, literal caption element conflicts with an exact image
  detail or with evidence that identifies this image as a different event or source.
- Missing identifiers, missing provenance, irrelevant evidence, unshown actions,
  inferred motives, and uncertainty are not contradictions.
- If textual or visual evidence independently establishes a distortion, choose that
  class over a secondary, inferred, or provenance-based cross-modal finding. Choose
  cross-modal when a specific image-caption conflict is the primary supported cause.
  If textual and visual findings both establish distortion, state which is primary.
- For every contradiction, name the exact claim and the exact conflicting fact or
  image cue. Do not predict Fake only because a claim is unverified or a finding is
  insufficient. Do not count specialist agreement as separate evidence.
- When available findings do not settle the task, choose the best-supported
  binary option and state the unresolved point. Missing evidence alone proves
  neither option. Do not apply an automatic Real or Fake fallback.

Return only these five fields, in this order. Put the labels first. Do not repeat
them or add a long step-by-step report:
Selected skills: <comma-separated exact identifiers passed in the route>
Judgement: Real|Fake
Class: real|textual_veracity_distortion|visual_veracity_distortion|cross_modal_consistency_distortion
Reason: one to three short sentences naming the decisive evidence or visible cue
Uncertainty: one short sentence, or none""")
    return "\n\n".join(sections)


def _v2_execution_instructions(selected_skills=None, router_result=None, router_model=None):
    """Load selected expert cores and the unified aggregation routine, not references."""
    expert_files = dict(zip(SPECIALIST_SKILLS, ("textual", "visual", "cross_modal")))
    if selected_skills is None:
        sections = ["ROUTING WORKFLOW:\n" + _read_skill("router")]
        selected = SPECIALIST_SKILLS
    else:
        sections = [f"ROUTE FROM {router_model}:\n" + json.dumps(router_result, ensure_ascii=False),
                    "Execute only the passed experts. Preserve unresolved questions; "
                    "do not treat the route as evidence or change it."]
        selected = [name for name in SPECIALIST_SKILLS if name in selected_skills]
    for name in selected:
        sections.append(f"EXPERT {name}:\n" + _read_skill(expert_files[name]))
    sections.append(aggregation_instructions())
    sections.append("""EVALUATION OUTPUT CONTRACT:
Use only the supplied media and fixed evidence; no retrieval tools are available.
Run the applicable routines once, combine their findings, then finish. Return only
these five fields, with no processing trace. Keep the whole answer within 150 words.
Complete the checks and final decision in this same response; do not stop at a plan.
Selected skills: <comma-separated exact identifiers, or none>
Judgement: Real|Fake
Class: real|textual_veracity_distortion|visual_veracity_distortion|cross_modal_consistency_distortion
Reason: one to three sentences naming the decisive assertion and observation/source
Uncertainty: one unresolved point, or none
Replace alternatives with one allowed value. An unresolved binary choice must keep
its uncertainty; missing evidence alone determines neither label.""")
    return "\n\n".join(sections)


def instructions_for_condition(condition):
    condition = "unified" if condition == "skill" else condition
    if condition == "baseline":
        return BASELINE_INSTRUCTIONS
    if condition == "unified":
        return unified_skill_instructions()
    if condition == "routed":
        return routed_skill_instructions()
    raise ValueError(f"Unknown condition: {condition!r}; expected one of {CONDITIONS}")


def prompt_manifest():
    bundle = skill_bundle_manifest()
    return {
        "skill_bundle_hash": bundle["bundle_hash"],
        "skill_files": bundle["files"],
        "skill_file_hashes": bundle["file_hashes"],
        "instruction_hashes": {
            condition: _sha256(instructions_for_condition(condition))
            for condition in CONDITIONS
        },
    }
