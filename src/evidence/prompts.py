"""Prompts for affirmative and negative evidence and scoring."""
from __future__ import annotations

from .intervals import Evidence, Interval

def build_evidence_prompt(
    side: str,
    query: str,
    region: Interval,
) -> str:
    assert side in {"affirmative", "negative"}

    if side == "affirmative":
        claim = "the clip SHOULD be included as part of the event described by the query"
        side_name = "Affirmative"
        stance = "INCLUDE"
        side_rule = """
You argue for INCLUDE.
Give one independent visual observation for each required dimension.
Be honest if a dimension is weak; the judge will decide its strength.
Do NOT borrow evidence from another dimension just to make the INCLUDE case stronger.
Do NOT use subject absence, event-not-started, or event-ended as positive evidence.
For compound queries, the clip may support one necessary stage, but do not claim missing stages are visible unless they are directly observed.
"""
    else:
        claim = "the disputed clip SHOULD NOT be included because it does not support the event described by the query"
        side_name = "Negative"
        stance = "EXCLUDE"
        side_rule = """
You argue for EXCLUDE.
Give one independent visual observation for each required dimension.
Be honest if a dimension is weak or unclear; the judge will decide its strength.
Negative evidence must identify a concrete boundary reason: wrong/missing essential participant, impossible relation, clearly different/opposite action, before-event, after-event, broken continuity, or a new episode.
Do NOT make exclusion evidence strong merely because one sub-action of a compound query is absent from this clip.
Do NOT repeat the same missing cue across multiple dimensions.
If no concrete negative cue is visible for a dimension, state that the dimension is weak/unclear instead of inventing a reason.
"""

    return f"""
You are the {side_name} side in a structured debate for temporal grounding.

Query:
{query}

Disputed clip:
[{region.start:.3f}, {region.end:.3f}] seconds

Task:
Argue that {claim}.

Important rules:
- Do NOT output sub-time-spans.
- NEVER use terms like "throughout the clip", "the whole clip", or specific time spans like "from 4.05s to 4.10s" in the reasoning.
- Use only visual facts supported by the sampled frames.
- Do not invent motion from a single static pose.
- Each evidence item must be atomic: one visual fact, one dimension.
- Do NOT reuse the same observation across dimensions. For example, participant absence cannot also be action evidence; distance cannot also be temporal continuity.
- Do NOT write conclusions like "this clip is not part of the event" as visual facts. Write the concrete visible cue instead.
- If a dimension cannot be judged from the sampled frames, say it is weak or unclear for that dimension instead of filling it with another dimension's fact.
- The reasoning may connect the visual_fact to the stance, but it must not introduce new visual facts not already stated in visual_fact.

{side_rule}

You MUST output exactly four evidence items, in this order:

1. participant_presence
Check only whether the required subject and target/object/person are visible and identifiable. Do not discuss their action or relation here.
Example positive: "The man with a dark hat is clearly visible, and the sitting woman is also visible."
Example negative: "There is no clearly visible man wearing a hat; only the sitting woman and another indistinct person are visible."

2. interaction_or_spatial_relation
Check only the interaction or spatial relation between the subject and the target/object/person in the query:
distance, relative position, facing direction, contact, whether the subject is before/near/past the target, or whether the target relation is visually plausible. Do not use participant absence or action absence as relation evidence.
NEVER use evidence that can only be verified through multiple frames, like "their distance shortened, which indicates they are walking towards each other".
Example positive: "The man is on the path toward the sitting woman and is oriented in her direction."
Example positive: "A and B are close enough and facing each other, with visible body contact or near-contact."
Example negative: "The man is far from the sitting woman, facing away from her, or already past her."
Example negative: "A and B are clearly separated, not facing each other, and no contact is visible."

3. action_observation
Check only whether the subject visually appears to perform the core action in the query. Do not use identity, distance, or generic non-visibility as action evidence.
Use concrete body/action cues. For example, for walking, use leg posture, walking stance, arm swing, body lean, or position change across sampled frames.
NEVER use evidence that can only be verified through multiple frames, like "he is moving, which indicates he is walking".
For contact/action queries, focus on the subject's concrete action, not the general relationship.
Example positive: "The man's legs form a walking stance, with one leg extended forward and the body leaning into a step."
Example positive: "The man's arm is extended toward the other person's hand, matching the action of pushing the hand away."
Example negative: "The man is standing upright with both feet planted, showing no clear walking posture."
Example negative: "The man's hands stay at his sides, with no visible pushing, reaching, or contact action."

4. temporal_continuity
Check only whether the sampled frames show query-relevant temporal continuity across the clip.
The evidence must connect the clip's position/action changes to the query, not just describe generic motion, static relation, or missing action.
Do NOT invent motion from one static frame.
For example:
For walking/approach queries, check whether the subject gets closer to the target, moves away, pauses within the same approach episode, or has already arrived.
For interaction/contact queries, check whether the subject-target relation is maintained, begins, ends, or breaks across the clip.

Example positive: "Across the sampled frames, the man in the hat appears progressively closer to the sitting woman, supporting the query that he walks to her."
Example positive: "Across the clip, A and B remain in close contact, supporting the query that A hugs B."
Example negative: "Across the sampled frames, the man in the hat appears farther from the sitting woman, contradicting the query that he walks to her."
Example negative: "Across the clip, A and B separate from contact, contradicting the query that A hugs B."

Return ONLY valid JSON:
{{
  "side": "{side}",
  "claim": "{stance.lower()}",
  "evidence": [
    {{
      "id": "{side[0].upper()}1",
      "dimension": "participant_presence",
      "visual_fact": "a concrete visual fact about participant visibility/identity in the whole clip",
      "reasoning": "why this fact supports the {side_name} stance"
    }},
    {{
      "id": "{side[0].upper()}2",
      "dimension": "interaction_or_spatial_relation",
      "visual_fact": "a concrete visual fact about relation/contact/distance/orientation in the whole clip",
      "reasoning": "why this fact supports the {side_name} stance"
    }},
    {{
      "id": "{side[0].upper()}3",
      "dimension": "action_observation",
      "visual_fact": "a concrete visual fact about the subject's core action in the whole clip",
      "reasoning": "why this fact supports the {side_name} stance"
    }},
    {{
        "id": "{side[0].upper()}4",
        "dimension": "temporal_continuity",
        "visual_fact": "a concrete visual fact about the trajectory/polyline or recent motion continuity in the whole clip",
        "reasoning": "why this fact supports the {side_name} stance"
    }}
  ]
}}
""".strip()


def build_video_score_prompt(
    query: str,
    side: str,
    evidence: Evidence,
) -> str:
    """Judge one image at a time and average frame confidence values for the video score."""
    dim = evidence.evidence_type
    return f"""
You are a strict image-text verifier for temporal grounding evidence.

You will see ONE annotated frame sampled from a disputed clip.
Your only job is to verify whether this frame supports the evidence's VISUAL FACT.
Do NOT decide whether the whole query is true, whether the clip should be included, or which side should win.
Do NOT give extra credit because the evidence sounds plausible.

Query context (for identifying the mentioned subject/object only):
{query}

Evidence side:
{side}

Evidence dimension:
{dim}

Evidence visual fact to verify:
{evidence.visual_fact}

Hard verification rules:
- Verify only concrete visible content in this image and its explicit annotations.
- Do not infer an action, intention, sequence, or event stage from the query wording alone.
- Keep dimensions decoupled. A fact about subject absence is participant_presence, not action_observation. A fact about distance/orientation is interaction_or_spatial_relation, not temporal_continuity.
- If the visual fact belongs to the wrong dimension or cannot be checked in this frame, cap confidence at 0.4 even if it may be true elsewhere.
- Do not repair vague or mixed evidence. If the visual_fact mixes dimensions, verify only the assigned dimension and cap confidence at 0.4 unless that assigned part alone is clear.
- Ignore Side's reasoning if it adds visible claims that are not present in the visual_fact.
- For negative or missing-action facts, distinguish "not visible in this frame" from "visually contradicted"; one frame with no visible action is at most weak support unless the pose/object state clearly contradicts the claimed action.
- For participant_presence, check whether the required people/objects are visible and identifiable.
- For interaction_or_spatial_relation, check distance, orientation, contact, facing direction, relative position, or target plausibility.
- For action_observation, check concrete body/object cues visible in the frame. A static pose can support an action only when the pose itself is diagnostic.
- For temporal_continuity, use only the red trajectory/polyline or other explicit multi-frame annotation. Without such support, do not infer continuity from a single frame.

Annotations:
- The red ellipse marks the subject mentioned in the query when available.
- For temporal_continuity, the red polyline marks the subject trajectory over nearby frames when available.

Scoring rule:
- confidence = 1.0: the frame clearly and specifically supports the visual fact.
- confidence = 0.7: the frame supports the fact but with minor ambiguity.
- confidence = 0.4: the frame gives weak, partial, or dimension-mismatched support.
- confidence = 0.0: the frame does not support the fact, contradicts it, or the fact is not visually checkable here.

Return ONLY valid JSON:
{{
  "confidence": 0.0,
  "reason": "brief reason based only on this image and its annotations"
}}
""".strip()

_TEXT_SCORE_JSON_FOOTER = """
Return ONLY valid JSON:
{
  "confidence": 0.0,
  "reason": "brief explanation of logical strength"
}
""".strip()


def _text_score_slot(side: str, dim: str) -> str:
    prefix = "A" if side == "affirmative" else "N"
    order = {
        "participant_presence": "1",
        "interaction_or_spatial_relation": "2",
        "action_observation": "3",
        "temporal_continuity": "4",
    }
    return f"{prefix}{order.get(dim, '?')}"


def _text_score_header(
    query: str,
    claim: str,
    slot: str,
    dim: str,
    evidence: Evidence,
) -> str:
    return f"""
You are a strict text-only logical judge for temporal grounding.

Assume the following visual fact is TRUE. Your job is to score how strongly this fact supports the side's binary claim for the DISPUTED CLIP.
Do NOT score whether the visual fact is true in the video. That is handled by a separate image verifier.
Only score logical relevance and strength on ONE evidence slot: {slot} ({dim}).

Query:
{query}

Side's claim:
{claim}

Evidence slot:
{slot}

Evidence dimension:
{dim}

Visual fact:
{evidence.visual_fact}

Side's reasoning:
{evidence.reasoning}
""".strip()

_TEXT_SCORE_PROMPTS: dict[tuple[str, str], tuple[str, str]] = {
    ("affirmative", "participant_presence"): (
        """
Core principles (A1 only):
- Treat the full query as the target event, including multi-step or compound actions.
- Score ONLY participant visibility/identity on this slot. Do not score action, relation, or continuity here.
- Penalize circular evidence that only restates "this is part of the event" without a concrete visibility fact.
- Ignore Side's reasoning when it adds facts not contained in the Visual fact.

Scoring guidance (A1):
- Score ONLY whether the people/animals named as actors in the query are present, visible, or identifiable in the clip.
- Participants = agents named in the query (e.g., "the man in blue", "the woman in white pants").
- NOT participants: props, tools, furniture, stools, flowers, bags, clothing items, objects being manipulated, or sub-actions — unless the query literally names them as an actor.
- If the query names multiple participants, evaluate each named person.
- Presence of required participants is usually necessary but weak for inclusion → typically 0.4.
- If a required participant is absent or not visible, that contradicts the include claim → 0.0.
""".strip(),
        """
Scoring rule (A1):
- If the evidence directly contradicts the include claim, confidence = 0.0.
- If the visual fact does not correspond to participant_presence, confidence must be <= 0.4.
- confidence = 1.0: decisive presence evidence for inclusion on this dimension (rare; presence alone is usually not decisive).
- confidence = 0.7: strong but not decisive presence evidence.
- confidence = 0.4: weak, local, or only a necessary condition (typical for visible required participants).
- confidence = 0.0: irrelevant, circular, dimension-mismatched, invented by reasoning, or supports exclusion.
""".strip(),
    ),
    ("negative", "participant_presence"): (
        """
Core principles (N1 only):
- Treat the full query as the target event, including multi-step or compound actions.
- Score ONLY participant visibility/identity on this slot. Do not score action, relation, or continuity here.
- Penalize circular evidence that only restates "this is not part of the event" without a concrete visibility fact.
- Ignore Side's reasoning when it adds facts not contained in the Visual fact.
- Absence or non-visibility of a query-required participant is the actual fact being scored, not failure to observe an action.

Scoring guidance (N1):
- Score ONLY whether the people/animals named as actors in the query are present, visible, or identifiable in the clip.
- Participants = agents named in the query (e.g., "the man in blue", "the woman in white pants", "the man in white").
- NOT participants: props, tools, furniture, stools, flowers, bags, clothing items, objects being manipulated, or sub-actions — unless the query literally names them as an actor.
- Read negated visibility literally: "not visible", "no visible [person]", and "not clearly visible [person]" mean ABSENCE of that person — not presence.
- Identity/target hedges are NOT absence: "identity not confirmed", "not confirmed as the subject", "cannot distinguish from other figures", "not clearly identifiable as the target" only express uncertainty about role/identity, not that the person is unseen.
- If the query names multiple participants, evaluate each named person. Explicit absence of a named participant is strong exclusion (0.7–1.0).
- Apply this checklist IN ORDER; STOP at the first matching item:
  (1) A query-named participant is explicitly absent or not visible — use ONLY these phrases: "not visible", "no visible [named person]", "not visible in any/all frames", "no clearly visible [named person]". NOT item (1): identity hedges ("not clearly identifiable"), empty furniture, missing props/objects, or "no one sitting on [chair]". → confidence 0.7–1.0. This applies even if another query-named participant is also affirmed present in the same sentence.
  (2) ANY query-named participant IS present, visible, or identifiable (including "visible throughout", "clearly visible", "is present", "visible inside", or the SAME descriptor as in the query) → confidence MUST be 0.0, never 0.4. This includes visible participants in any pose (lying, sitting, standing, reclined) — pose/state belongs to action_observation, not absence. If the fact says "man in black clothes is visible throughout" and the query names "man in black clothes", score 0.0 even when the sentence continues with identity hedges about that same person.
  (3) A query-named participant IS present/visible, but the visual fact only denies a prop/object/furniture (empty chair, stool, flowers, bag, kettle, post, no one sitting on a chair) or an unnamed/other auxiliary person ("no other person visible") → confidence MUST be 0.0, never 0.7.
  (4) A query-named participant IS present/visible, and any trailing clause is only an identity/target hedge about a DIFFERENT query-named person ("not clearly identifiable as the target", "identity ambiguous") without explicit non-visibility from item (1) → confidence MUST be 0.0.
  (5) Otherwise vague, hedged without visibility denial, or partial-frame → 0.4.
""".strip(),
        """
Scoring rule (N1):
- If the evidence directly contradicts the exclude claim, confidence = 0.0.
- If the visual fact does not correspond to participant_presence, confidence must be <= 0.4.
- confidence = 1.0: decisive absence of the query-required participant in the clip.
- confidence = 0.7: strong but not decisive absence evidence.
- confidence = 0.4: vague, hedged without visibility denial, or partial-frame.
- confidence = 0.0: a query-named subject is confirmed present, or evidence is irrelevant/circular/dimension-mismatched.
- Follow the N1 checklist above instead of generic "necessary condition" reasoning. STOP at the first matching checklist item.
- Never use "necessary but not sufficient" to give 0.4 or 0.7 when a query-named subject is confirmed present (that must be 0.0).
- Never use "missing prop/object" or identity/target hedges to give 0.7 when a query-named subject is present (that must be 0.0).
""".strip(),
    ),
    ("affirmative", "interaction_or_spatial_relation"): (
        """
Core principles (A2 only):
- Treat the full query as the target event, including multi-step or compound actions.
- A disputed clip can be valid if it contains one necessary stage of a compound event, even if other stages are absent in that clip.
- Score ONLY spatial relation, orientation, distance, contact, or target plausibility on this slot.
- Penalize circular evidence that only restates "this is part of the event" without a concrete relation fact.
- Ignore Side's reasoning when it adds facts not contained in the Visual fact.

Scoring guidance (A2):
- Correct target relation, orientation, distance, or contact supports inclusion when that relation is required by the current event stage.
- A relation cue for one stage of a compound query can support inclusion even if later stages are absent in this clip.
- Wrong target, impossible contact, or clearly broken relation that contradicts the required stage weakens inclusion.
""".strip(),
        """
Scoring rule (A2):
- If the evidence directly contradicts the include claim, confidence = 0.0.
- If the visual fact does not correspond to interaction_or_spatial_relation, confidence must be <= 0.4.
- confidence = 1.0: decisive relation evidence for inclusion on this dimension.
- confidence = 0.7: strong but not decisive relation evidence.
- confidence = 0.4: weak, local, indirect, or only a necessary condition.
- confidence = 0.0: irrelevant, circular, dimension-mismatched, invented by reasoning, or supports exclusion.
""".strip(),
    ),
    ("negative", "interaction_or_spatial_relation"): (
        """
Core principles (N2 only):
- Treat the full query as the target event, including multi-step or compound actions.
- Score ONLY spatial relation, orientation, distance, contact, or target plausibility on this slot.
- Reward evidence that distinguishes boundary status via relation: before-event, within-event, after-event, or different target.
- Penalize circular evidence that only restates "this is not part of the event" without a concrete relation fact.
- Ignore Side's reasoning when it adds facts not contained in the Visual fact.

Scoring guidance (N2):
- Wrong target, impossible contact, facing away, already passed the target, or a broken relation supports exclusion when it marks before/after/different action.
- A missing relation cue by itself is usually weak unless it clearly marks the wrong event stage or a different target.
""".strip(),
        """
Scoring rule (N2):
- If the evidence directly contradicts the exclude claim, confidence = 0.0.
- If the visual fact does not correspond to interaction_or_spatial_relation, confidence must be <= 0.4.
- confidence = 1.0: decisive relation evidence for exclusion, usually with a concrete before/after/different-event cue.
- confidence = 0.7: strong but not decisive relation evidence.
- confidence = 0.4: weak, local, indirect, unclear relation, or only a necessary condition.
- confidence = 0.0: irrelevant, circular, dimension-mismatched, invented by reasoning, or supports inclusion.
""".strip(),
    ),
    ("affirmative", "action_observation"): (
        """
Core principles (A3 only):
- Treat the full query as the target event, including multi-step or compound actions.
- A disputed clip can be valid if it contains one necessary stage of a compound event, even if other stages are absent in that clip.
- Score ONLY visible action cues, poses, or object manipulations on this slot.
- Penalize circular evidence that only restates "this is part of the event" without a concrete action fact.
- Ignore Side's reasoning when it adds facts not contained in the Visual fact.

Scoring guidance (A3):
- A visible core action or a diagnostic pose/object manipulation can strongly support inclusion.
- One visible sub-action of a compound query can support inclusion even if other sub-actions are absent in this clip.
- Lack of the full compound action is weak for exclusion on the affirmative side.
""".strip(),
        """
Scoring rule (A3):
- If the evidence directly contradicts the include claim, confidence = 0.0.
- If the visual fact does not correspond to action_observation, confidence must be <= 0.4.
- confidence = 1.0: decisive action evidence for inclusion on this dimension.
- confidence = 0.7: strong but not decisive action evidence.
- confidence = 0.4: weak, local, indirect, unclear action, or only a necessary condition.
- confidence = 0.0: irrelevant, circular, dimension-mismatched, invented by reasoning, or supports exclusion.
""".strip(),
    ),
    ("negative", "action_observation"): (
        """
Core principles (N3 only):
- Treat the full query as the target event, including multi-step or compound actions.
- Score ONLY visible action cues, poses, or object manipulations on this slot.
- Do not let a negative fact about one missing sub-action automatically reject a compound-event clip. It is strong only if that missing sub-action is required at this exact clip boundary or if the fact shows the event has not started, has already ended, or is a different event.
- Treat non-observation carefully: a missing action cue or unclear motion is usually weak for exclusion.
- Penalize circular evidence that only restates "this is not part of the event" without a concrete action fact.
- Ignore Side's reasoning when it adds facts not contained in the Visual fact.

Scoring guidance (N3):
- Clearly unrelated or opposite action is strong for exclusion.
- Lack of one sub-action is weak for exclusion in compound queries unless the query stage being judged requires that sub-action here.
- A visible core action that matches the query weakens exclusion on this dimension.
""".strip(),
        """
Scoring rule (N3):
- If the evidence directly contradicts the exclude claim, confidence = 0.0.
- If the visual fact does not correspond to action_observation, confidence must be <= 0.4.
- confidence = 1.0: decisive action evidence for exclusion, usually with a concrete before/after/different-event or opposite-action cue.
- confidence = 0.7: strong but not decisive action evidence.
- confidence = 0.4: weak, local, indirect, non-observation, unclear motion, or only a necessary condition.
- confidence = 0.0: irrelevant, circular, dimension-mismatched, invented by reasoning, or supports inclusion.
""".strip(),
    ),
    ("affirmative", "temporal_continuity"): (
        """
Core principles (A4 only):
- Treat the full query as the target event, including multi-step or compound actions.
- Score ONLY temporal continuity or clip-boundary status on this slot.
- Penalize circular evidence that only restates "this is part of the event" without a concrete continuity fact.
- Ignore Side's reasoning when it adds facts not contained in the Visual fact.

Scoring guidance (A4):
- Continuity with the neighboring event segment is strong inclusion evidence, especially for walking, approach, separation, contact, and sustained interactions.
- Progressive approach, maintained contact, or same continuous episode supports inclusion.
""".strip(),
        """
Scoring rule (A4):
- If the evidence directly contradicts the include claim, confidence = 0.0.
- If the visual fact does not correspond to temporal_continuity, confidence must be <= 0.4.
- confidence = 1.0: decisive continuity evidence for inclusion on this dimension.
- confidence = 0.7: strong but not decisive continuity evidence.
- confidence = 0.4: weak, local, indirect, unclear continuity, or only a necessary condition.
- confidence = 0.0: irrelevant, circular, dimension-mismatched, invented by reasoning, or supports exclusion.
""".strip(),
    ),
    ("negative", "temporal_continuity"): (
        """
Core principles (N4 only):
- Treat the full query as the target event, including multi-step or compound actions.
- Score ONLY temporal continuity or clip-boundary status on this slot.
- Reward evidence that distinguishes boundary status: before-event, within-event, after-event, same continuous episode, or new/different action.
- Treat non-observation carefully: unclear motion or weak continuity sampling is usually weak for exclusion.
- Penalize circular evidence that only restates "this is not part of the event" without a concrete continuity fact.
- Ignore Side's reasoning when it adds facts not contained in the Visual fact.

Scoring guidance (N4):
- A clear transition to a new action, completed action, reversal, long pause, or broken continuity is strong exclusion evidence.
- Continuity with the query-relevant neighboring segment weakens exclusion on this dimension.
""".strip(),
        """
Scoring rule (N4):
- If the evidence directly contradicts the exclude claim, confidence = 0.0.
- If the visual fact does not correspond to temporal_continuity, confidence must be <= 0.4.
- confidence = 1.0: decisive continuity evidence for exclusion, usually with a concrete before/after/different-event cue.
- confidence = 0.7: strong but not decisive continuity evidence.
- confidence = 0.4: weak, local, indirect, non-observation, unclear continuity, or only a necessary condition.
- confidence = 0.0: irrelevant, circular, dimension-mismatched, invented by reasoning, or supports inclusion.
""".strip(),
    ),
}


def build_text_score_prompt(
    query: str,
    side: str,
    evidence: Evidence,
) -> str:
    if side == "affirmative":
        claim = "the disputed clip should be included as part of the event described by the query"
    else:
        claim = "the disputed clip should NOT be included as part of the event described by the query"

    dim = evidence.evidence_type
    slot = _text_score_slot(side, dim)
    guidance, scoring = _TEXT_SCORE_PROMPTS[(side, dim)]

    return "\n\n".join(
        [
            _text_score_header(query, claim, slot, dim, evidence),
            guidance,
            scoring,
            _TEXT_SCORE_JSON_FOOTER,
        ]
    )
