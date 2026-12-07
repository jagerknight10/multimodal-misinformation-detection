"""M4FC-specific baseline and routed prompts for binary verdict prediction."""

import hashlib

from ..prompts import _read_skill


BASELINE_INSTRUCTIONS = """You are evaluating a multimodal fact-checking benchmark.
Given one image, its English claim, and the supplied M4FC reverse-image-search
evidence, decide whether the claim is true or false.

Assess the claim, the image, and the evidence. A genuine image can still support a
false claim when it is paired with the wrong event, date, place, person, or context.
Do not label a claim true only because the image looks authentic. Do not label a claim
false only because the supplied evidence is missing, incomplete, or unrelated. Use
the evidence as supplied. Do not perform live search or use hidden dataset metadata.

Return a concise reason, then end with exactly one line:
Verdict: true
or
Verdict: false

Use `true` only when the claim is supported by the image and relevant evidence. Use
`false` when the claim is contradicted by the image or relevant evidence, including
out-of-context, manipulated-image, and AI-generated-image cases. If the input does
not support either decision, state the uncertainty and choose the best-supported
binary verdict."""


def _skill_texts():
    return {
        "router": _read_skill("router"),
        "textual": _read_skill("textual"),
        "visual": _read_skill("visual"),
        "cross_modal": _read_skill("cross_modal"),
    }


def routed_instructions():
    skills = _skill_texts()
    return "\n\n".join([
        "M4FC ROUTING INSTRUCTIONS:\n" + skills["router"],
        "SPECIALIST: TEXTUAL FACTUALITY\n" + skills["textual"],
        "SPECIALIST: VISUAL MANIPULATION\n" + skills["visual"],
        "SPECIALIST: IMAGE-CLAIM CONSISTENCY\n" + skills["cross_modal"],
        """M4FC FINAL VERDICT AND AGGREGATION:
Use only the specialists that answer a clear question. Combine their findings and
the supplied evidence to make one M4FC verdict. The M4FC target is binary: true or
false. Do not output a textual, visual, or cross-modal distortion class.

Remember that a genuine photograph can be paired with a false claim about its event,
date, place, or people. Image authenticity alone does not determine the verdict.
Missing or unrelated evidence proves neither option. Keep the literal claim separate
from added context. Speech and visible post text can repeat a claim without verifying
it. Choose the best-supported binary option and state unresolved uncertainty.
Return only four concise fields, with no processing trace:
Selected skills: <selected specialist names, or none>
Verdict: true|false
Reason: <one to three sentences with the exact observation or source fact>
Uncertainty: <unresolved point, or none>

Replace `true|false` with exactly one value. Do not repeat the decision.""",
    ])


def evidence_text(record):
    entries = record.get("evidence", [])
    if not entries:
        return (
            "M4FC REVERSE-IMAGE-SEARCH EVIDENCE:\n"
            "No text evidence was available for this image in the released evidence set."
        )
    lines = [
        "M4FC REVERSE-IMAGE-SEARCH EVIDENCE (released, fixed for both conditions):"
    ]
    for index, entry in enumerate(entries, 1):
        lines.append(f"{index}. Source page: {entry.get('url', '')}")
        lines.append(str(entry.get("text", "")))
    return "\n".join(lines)


def prompt_text(record):
    return f"Claim:\n{record['text']}\n\n{evidence_text(record)}"


def instructions_for(condition):
    if condition == "baseline":
        return BASELINE_INSTRUCTIONS
    if condition == "routed":
        return routed_instructions()
    raise ValueError(f"Unsupported M4FC condition: {condition!r}")


def prompt_hash(condition):
    return hashlib.sha256(instructions_for(condition).encode("utf-8")).hexdigest()
