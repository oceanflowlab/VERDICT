"""Affirmative and negative prompts for coarse temporal continuity evidence and its video and text judgments."""
from __future__ import annotations

from typing import Optional

from .intervals import Evidence, Interval

_TC_DEFINITION = """
Temporal continuity (this pipeline ONLY):
- Consensus = both candidates agree; disputed clip = non-consensus region under INCLUDE/EXCLUDE.
- CONTINUOUS = one uninterrupted query-relevant activity episode across consensus → disputed clip.
- NOT CONTINUOUS = obvious episode boundary FOR THE QUERY EVENT between them.

Query-relevant = the query's main subject(s) and activity phase — not bystanders or generic scene motion.
Not fine-grained pose scoring; micro head/gaze/expression alone is not an episode boundary.
"""

_QUERY_RELEVANCE = """
Query relevance (read the query first):
- Score how strongly the evidence supports the side's claim; cite only visual_fact + reasoning.
- Do not import query verbs/facts absent from the evidence text.
- Affirmative: first check whether the evidence's described subject/scene matches the query's main subject — wrong subject or unrelated scene → low score even if wording sounds continuous.
- Negative (camera cut): a clearly described cut/shot change can support EXCLUDE without deep query tie; score by how clear the cut argument is.
- Negative (otherwise): need query-subject phase change — bystander/group motion alone stays weak (0.4 or below).
"""

_NEGATIVE_EXTRA = """
Negative: obvious camera cut / shot change at consensus→clip is valid EXCLUDE evidence (score by clarity: 1.0/0.7/0.4).
If NOT about a camera cut, the argument must be query-subject relevant.
"""

_TEXT_SCORE_CALIBRATION_AFF = """
Affirmative calibration (visual_fact is often a template — score from reasoning AND query-subject match):

SUBJECT CHECK (do this first): Who does the query describe? Who does the evidence describe?
- 0.7+ only if they clearly match (same person/role the query is about).
- 0.4 if evidence describes a different person, bystander, or unrelated scene while claiming generic "continuity".
- 0.0 if reasoning describes a break, or the described episode clearly is not the query subject's event.

1.0 — query subject specifically continues the same activity phase across consensus→clip (decisive carry-over).

0.7 — query subject named with concrete continuing phase/motion; minor gaps OK.

0.4 — generic same-scene / no-break wording only; OR continuity is about non-query characters; OR query subject not clearly involved.

Illustrative: query "woman on bed pulled by man in white" but evidence only describes nun + man at doorway → 0.4 (wrong subject/scene for this query), not 0.7.
"""

_TEXT_SCORE_CALIBRATION_NEG = """
Negative calibration (do NOT copy scores — match strength):

1.0 — hard camera cut OR unmistakable query-subject episode break (new shot, subject gone, or clear phase reset).

0.7 — solid cut or query-subject break, but description leaves minor ambiguity.

0.4 — WEAK / COMMON: micro grip/posture/framing tweak; group/bystander motion; vague "episode boundary" without query-subject phase change; NOT a camera-cut claim.

0.0 — visual_fact+reasoning argue continuity / no break — EXCLUDE unsupported.
"""

_EVIDENCE_FORBIDDEN = """
FORBIDDEN (both sides):
- Do NOT argue from subject absence, invisible subject, or "action not happening / not present".
- Judge ONLY whether the same query-relevant episode continues from consensus into the disputed clip.
"""


def build_temporal_evidence_prompt(
    side: str,
    query: str,
    clip: Interval,
    consensus: Optional[Interval],
    evidence_window: Interval,
) -> str:
    assert side in {"affirmative", "negative"}

    cons_block = (
        f"Consensus region (both candidates agree): [{consensus.start:.3f}, {consensus.end:.3f}] seconds."
        if consensus is not None
        else "Consensus region: none (the two candidate spans do not overlap)."
    )

    if side == "affirmative":
        side_name = "Affirmative"
        stance = "INCLUDE"
        task_block = """
Task (COARSE): argue the disputed clip continues the consensus segment for the query — no obvious episode switch.
- Same query subject/scene continues; no clear reset or hard break at the consensus→clip boundary.
- Do NOT over-specify fine actions; do NOT claim subject/action absence.
"""
        fact_hint = "coarse visual fact: same subject/scene continues, no obvious switch from consensus to clip"
        reasoning_hint = "why this supports INCLUDE (same episode, no clear break)"
    else:
        side_name = "Negative"
        stance = "EXCLUDE"
        task_block = """
Task (SPECIFIC): argue the disputed clip does NOT continue the consensus segment.
- Option A — camera cut: obvious shot change / hard edit / camera angle jump at consensus→clip (describe what changes).
- Option B — query-subject break: observable discontinuity on the query subject(s) across consensus→clip.
If NOT a camera-cut claim, must concern query subject(s) — not bystander/group motion alone.
Avoid micro head/gaze only; do not import query verbs not visible in the frames.
"""
        fact_hint = "visible camera cut OR query-subject discontinuity between consensus and clip"
        reasoning_hint = "why this supports EXCLUDE (cut-based or query-subject break)"

    extra = _NEGATIVE_EXTRA if side == "negative" else ""

    return f"""
You are the {side_name} side. Produce exactly ONE temporal_continuity evidence item.

Query (tie evidence to this subject and activity phase):
{query}

Disputed clip: [{clip.start:.3f}, {clip.end:.3f}] s
{cons_block}

Images cover [{evidence_window.start:.3f}, {evidence_window.end:.3f}] s (consensus boundary → disputed clip).
Yellow * (bottom-right) = inside disputed clip; unmarked = context only.

{task_block}
{extra}

{_TC_DEFINITION}
{_EVIDENCE_FORBIDDEN}

Return ONLY valid JSON:
{{
  "side": "{side}",
  "claim": "{stance.lower()}",
  "evidence": [
    {{
      "id": "{side[0].upper()}1",
      "dimension": "temporal_continuity",
      "visual_fact": "{fact_hint}",
      "reasoning": "{reasoning_hint}"
    }}
  ]
}}
""".strip()

_VIDEO_SCORE_CALIBRATION_AFF = """
Affirmative video calibration (score video support for reasoning; use 1.0 / 0.7 / 0.4 / 0.0):

1.0 — reasoning describes query-subject continuation; video shows seamless same episode across consensus→disputed (*).
0.7 — mostly matches; minor boundary ambiguity but no clear break.
0.4 — weak match; generic reasoning or video only partly supports the claim.
0.0 — video contradicts reasoning (clear cut/reset while reasoning claims continue).
"""

_VIDEO_SCORE_CALIBRATION_NEG = """
Negative video calibration (score video support for reasoning; use 1.0 / 0.7 / 0.4 / 0.0):

1.0 — reasoning describes hard cut or clear query-subject break; video clearly shows it.
0.7 — mostly matches; visible cut or phase break with minor ambiguity.
0.4 — weak match; reasoning vague or video does not clearly show the claimed break.
0.0 — video contradicts reasoning (e.g. reasoning says subject absent in consensus but subject is visible; or claims cut but no cut seen).
"""


def build_temporal_video_score_prompt(
    query: str,
    side: str,
    clip: Interval,
    consensus: Optional[Interval],
    judge_window: Interval,
    evidence: Evidence,
) -> str:
    cons_txt = (
        f"[{consensus.start:.3f}, {consensus.end:.3f}]"
        if consensus is not None
        else "N/A (non-overlapping candidates)"
    )

    if side == "affirmative":
        verify_block = """
Affirmative — does the VIDEO support the evidence reasoning?
- Watch the full clip; disputed frames have yellow * and cyan border.
- Score how well visible frames match what reasoning claims at the consensus↔disputed boundary.
- Same people in frame ≠ automatic match if reasoning claims a specific continuing phase.

1.0 / 0.7 / 0.4 / 0.0 — match strength of video↔reasoning agreement (not query relevance alone).
"""
        calibration = _VIDEO_SCORE_CALIBRATION_AFF
        json_example = 0.7
        json_hint = "0.7 when video mostly supports reasoning; 0.0 when video contradicts"
    else:
        verify_block = """
Negative — does the VIDEO support the evidence reasoning?
- If reasoning claims camera cut / shot change: is a clear cut visible?
- Otherwise: does video show the query-subject phase break reasoning describes?
- If reasoning contradicts what you see (e.g. claims subject absent but visible) → 0.0.

1.0 / 0.7 / 0.4 / 0.0 — match strength of video↔reasoning agreement.
"""
        calibration = _VIDEO_SCORE_CALIBRATION_NEG
        json_example = 0.4
        json_hint = "0.0 when video contradicts reasoning; 1.0 when cut/break clearly visible"

    return f"""
You are a temporal-continuity video judge. Score how well the VIDEO supports the evidence REASONING.

Video (~{judge_window.duration():.1f}s, window [{judge_window.start:.3f}, {judge_window.end:.3f}] s):
- Red ellipse = query subject (when bbox exists).
- Disputed clip [{clip.start:.3f}, {clip.end:.3f}] s: cyan border, "DISPUTED", yellow * on each frame.
- Other frames = consensus-side context. Full consensus span: {cons_txt}.

Query (context only): {query}
Side: {side}

Visual fact:
{evidence.visual_fact}

Reasoning (verify against video — score support/contradiction):
{evidence.reasoning}

{verify_block}

{calibration}

Rules:
- Use exactly one of 1.0, 0.7, 0.4, 0.0 — pick the tier that matches video↔reasoning agreement.
- Do NOT default every case to the same score.
- Reason must cite what you saw vs what reasoning claims.

Return ONLY valid JSON. confidence must be exactly 1.0, 0.7, 0.4, or 0.0 ({json_hint}):
{{
  "confidence": {json_example},
  "reason": "1–2 sentences: video vs reasoning match or contradiction"
}}
(Replace the number with your chosen tier — it is not a default.)
""".strip()


def build_temporal_text_score_prompt(
    query: str,
    side: str,
    clip: Interval,
    consensus: Optional[Interval],
    evidence: Evidence,
) -> str:
    cons_txt = (
        f"[{consensus.start:.3f}, {consensus.end:.3f}]"
        if consensus is not None
        else "none"
    )

    if side == "affirmative":
        claim = (
            "INCLUDE this clip in the query event's temporal span (same query-grounding episode as consensus)."
        )
        guidance = """
Affirmative text scoring (assume visual_fact true):
- Step 1 — subject match: compare query subject(s) to who the evidence actually describes. Wrong person, bystander-only, or clearly different scene → 0.4 (or 0.0 if it contradicts INCLUDE).
- Step 2 — if subject matches, score continuation strength:
  · 1.0: decisive query-subject carry-over across consensus→clip.
  · 0.7: query subject named with concrete continuing phase/motion.
  · 0.4: subject match weak/unclear, or only generic "same scene / no break" with no query-subject detail.
  · 0.0: break, reset, or separate phase in the reasoning.
Do NOT give 0.7 for generic continuity about other people while the query subject is absent or unclear in the evidence text.
If the evidence clearly describes the wrong subject (not the query's main person/role), score 0.4 or below — even if the wording sounds continuous.
"""
        calibration = _TEXT_SCORE_CALIBRATION_AFF
        score_rules = """
- Affirmative: wrong subject / wrong scene for the query → 0.4; matching query subject + solid continuation → 0.7–1.0.
- Not every affirmative should be 0.7 — doubly-generic or subject-mismatched evidence stays at 0.4.
"""
        json_hint = "0.7 only when query subject matches AND reasoning shows continuation; 0.4 for wrong subject or generic-only"
    else:
        claim = (
            "EXCLUDE this clip from the query event's temporal span (different query-grounding episode from consensus)."
        )
        guidance = """
Negative text scoring (assume visual_fact true):
- Camera cut / shot change / hard edit: score by clarity (1.0 obvious, 0.7 clear, 0.4 vague mention only).
- NOT a camera-cut claim: need query-subject phase break for 0.7+; bystander/group/micro-motion → 0.4; argues continuity → 0.0.
- Do not import query verbs absent from the evidence.
Grip/posture tweak, slight framing shift, or "group focus" without query-subject reset → 0.4, not 0.7 or 1.0.
"""
        calibration = _TEXT_SCORE_CALIBRATION_NEG
        score_rules = """
- Negative: micro-motion / group-only / vague break → 0.4; clear camera cut or query-subject phase break → 0.7–1.0.
- Many weak negative arguments are 0.4; that does not apply to affirmative scoring.
"""
        json_hint = "0.4 when weak/non-cut; 0.7–1.0 when cut or query-subject break is clear"

    extra = _NEGATIVE_EXTRA if side == "negative" else ""
    json_example = 0.7 if side == "affirmative" else 0.4

    return f"""
Text-only logical judge. Assume visual_fact is TRUE; do NOT re-verify the video.
Score how strongly the evidence supports the side's interval claim — use the full scale; cases differ in strength.

Query: {query}
Consensus: {cons_txt}
Disputed clip: [{clip.start:.3f}, {clip.end:.3f}] s

Claim: {claim}

Visual fact:
{evidence.visual_fact}

Reasoning:
{evidence.reasoning}

{guidance}
{extra}

{_QUERY_RELEVANCE}
{_TC_DEFINITION}

{calibration}

Scoring rules:
- Use exactly one of 1.0, 0.7, 0.4, 0.0 — match argument strength; never give the same score to every case.
{score_rules}
- Reserve 1.0 for decisive support only.

Return ONLY valid JSON. confidence must be exactly 1.0, 0.7, 0.4, or 0.0 ({json_hint}):
{{
  "confidence": {json_example},
  "reason": "1–2 sentences tied to visual_fact+reasoning only"
}}
(Replace the number with your chosen tier — it is not a default.)
""".strip()
