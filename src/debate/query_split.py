"""Normalize the sub-events returned by query splitting.

Limit the count to one plus the number of “then” clauses, capped at four.
Drop events whose main verb is absent from the query. Within a clause, merge
adjacent actions by the same actor for terminal states, parallel objects, or
continuous motion. If still over budget, group by “then” clause or merge the
adjacent pair with the highest Jaccard similarity. Deduplicate adjacent
actions when their similarity is at least 0.85.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

from evidence.score_io import extract_json_obj

_MAX_SUB_EVENTS = 4

_THEN_RE = re.compile(r"\b(?:and\s+)?then\b", re.I)
_SUBJECT_RE = re.compile(
    r"^(the\s+.+?)\s+(?:"
    r"walks|turns|holds|stands|comes|picks|puts|takes|reaches|opens|pushes|pulls|"
    r"speaks|says|bends|carries|follows|presses|squats|leans|looks|raises|hands|"
    r"goes|smokes|touches|pats|does|stops|pauses|places|gets|lifts|runs|jumps|"
    r"hits|drinks|hugs|releases|shakes|dismounts|rides|ties|pours|gives|remains"
    r")\b",
    re.I,
)
_TERMINAL_RE = re.compile(
    r"^(?:.*?\s+)?(?:stops?|pauses?|stands by|stands still|remains still)\.?\s*$", re.I
)
_MOTION_HEADS = frozenset({"walk", "walks", "come", "comes", "hold", "holds"})


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _tokens(s: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", _norm(s))


def _subject(ev: str) -> str:
    m = _SUBJECT_RE.match(ev.strip())
    return m.group(1).lower() if m else ""


def _subject_display(ev: str) -> str:
    m = _SUBJECT_RE.match(ev.strip())
    if m:
        return ev.strip()[m.start(1) : m.end(1)]
    return ""


def _action(ev: str) -> str:
    s = _subject(ev)
    t = _norm(ev)
    return t.replace(s, "", 1).strip() if s else t


def _head(ev: str) -> str:
    t = _tokens(_action(ev))
    return t[0] if t else ""


def _join(a: str, b: str) -> str:
    """Join actions by the same actor, keeping the subject only once."""
    b = b.strip()
    if not b:
        return a
    subj_a, subj_b = _subject(a), _subject(b)
    act_b = _action(b)
    if subj_a and subj_a == subj_b and act_b:
        clause = act_b if act_b[0].islower() else act_b[0].lower() + act_b[1:]
        return f"{a.rstrip('.')}, {clause}"
    if not _subject(b) and act_b:
        clause = act_b if act_b[0].islower() else act_b[0].lower() + act_b[1:]
        return f"{a.rstrip('.')}, {clause}"
    return f"{a.rstrip('.')}, {b[0].lower() + b[1:]}"


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_tokens(a)), set(_tokens(b))
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def _then_n(q: str) -> int:
    return len(_THEN_RE.findall(q))


def _clauses(q: str) -> List[str]:
    ps = re.split(r"\s*(?:;|\.\s*|\b(?:and\s+)?then\b)\s*", q, flags=re.I)
    return [p.strip() for p in ps if p.strip()]


def _same_slice(q: str, a: str, b: str) -> bool:
    ta, tb = set(_tokens(a)), set(_tokens(b))
    for c in _clauses(q) or [q]:
        ct = set(_tokens(c))
        if ta <= ct and tb <= ct:
            return True
    return False


def is_terminal_tail(ev: str) -> bool:
    return bool(_TERMINAL_RE.match(ev.strip()))


def _budget(q: str, n: int) -> int:
    t = _then_n(q)
    if t > 0:
        return min(t + 1, _MAX_SUB_EVENTS)
    return n if n <= _MAX_SUB_EVENTS else _MAX_SUB_EVENTS


def _drop_ungrounded(q: str, events: List[str]) -> List[str]:
    qset = set(_tokens(q))
    out: List[str] = []
    for ev in events:
        act = _tokens(_action(ev))
        if not act:
            continue
        if act[0] in qset:
            out.append(ev)
            continue
        if act[0] in {"does", "is", "doing"} and not (qset & {"does", "do", "doing", "is"}):
            continue
        stem = act[0].rstrip("s")
        if stem and any(t.startswith(stem) or stem.startswith(t) for t in qset):
            out.append(ev)
            continue
        miss = sum(1 for t in act if t not in qset)
        if miss < max(2, len(act) // 2):
            out.append(ev)
    return out or events


def _merge_pair_if_warranted(q: str, a: str, b: str) -> bool:
    if _subject(a) != _subject(b) or not _subject(a):
        return False
    if not _same_slice(q, a, b):
        return False
    if is_terminal_tail(b) and re.search(r"\b(?:stop|stops|pause|pauses)\b", q, re.I):
        return True
    if _head(a) == _head(b) and re.search(r"\band (?:the|a|another|other)\b", q, re.I):
        return True
    if _then_n(q) == 0 and _head(a) in _MOTION_HEADS and _head(b) in _MOTION_HEADS | {"walk", "walks"}:
        return True
    return False


def _merge_two(q: str, events: Sequence[str]) -> List[str]:
    if len(events) != 2:
        return list(events)
    return [_join(events[0], events[1])] if _merge_pair_if_warranted(q, events[0], events[1]) else list(events)


def _merge_motion_stop_before_then(q: str, events: List[str]) -> List[str]:
    if _then_n(q) == 0 or len(events) < 3:
        return events
    for i in range(len(events) - 1):
        if is_terminal_tail(events[i + 1]) and _head(events[i]) in _MOTION_HEADS:
            return events[:i] + [_join(events[i], events[i + 1])] + events[i + 2 :]
    return events


def _merge_parallel_verbs(q: str, events: List[str]) -> List[str]:
    if not re.search(r"\band (?:the|a|another|other)\b", q, re.I):
        return events
    out = [events[0]]
    for ev in events[1:]:
        p = out[-1]
        if _subject(p) == _subject(ev) and _head(p) == _head(ev):
            out[-1] = _join(p, ev)
        else:
            out.append(ev)
    return out


def _dedupe(events: List[str]) -> List[str]:
    out = [events[0]]
    for ev in events[1:]:
        if _jaccard(_action(out[-1]), _action(ev)) >= 0.85:
            continue
        out.append(ev)
    return out


def _subevents_from_query_phases(q: str, events: List[str]) -> List[str]:
    """Rebuild each “then” clause as a complete sub-event using the subject identified by the model."""
    clauses = _clauses(q)
    if len(clauses) <= 1:
        return events
    subj = ""
    for ev in events:
        cand = _subject_display(ev)
        if len(cand) > len(subj):
            subj = cand
    if not subj:
        return events
    subj_lower = _norm(subj)
    out: List[str] = []
    for clause in clauses:
        c = clause.strip().rstrip(".,;")
        if not c:
            continue
        if _norm(c).startswith(subj_lower):
            out.append(c[0].upper() + c[1:] if c else c)
        else:
            joined = c[0].lower() + c[1:] if c else c
            out.append(f"{subj} {joined}")
    return out if out else events


def _compress_to(events: List[str], target: int) -> List[str]:
    out = list(events)
    while len(out) > target and len(out) > 1:
        best_i, best_s = 0, -1.0
        for i in range(len(out) - 1):
            s = _jaccard(_action(out[i]), _action(out[i + 1]))
            if s > best_s:
                best_s, best_i = s, i
        out = out[:best_i] + [_join(out[best_i], out[best_i + 1])] + out[best_i + 2 :]
    return out


def postprocess_sub_events(sub_events: Sequence[str], query: str = "") -> List[str]:
    if not sub_events:
        return []
    q = query or ""
    out = [str(x).strip() for x in sub_events if str(x).strip()]
    if len(out) <= 1:
        return out

    out = _drop_ungrounded(q, out)
    out = _merge_two(q, out)
    out = _merge_motion_stop_before_then(q, out)
    out = _merge_parallel_verbs(q, out)
    out = _dedupe(out)

    bgt = _budget(q, len(out))
    n_then = _then_n(q)
    if n_then > 0 and len(out) > bgt:
        out = _subevents_from_query_phases(q, out)
    elif len(out) > bgt:
        out = _compress_to(out, bgt)
    if len(out) > _MAX_SUB_EVENTS:
        out = _compress_to(out, _MAX_SUB_EVENTS)

    return out if out else [str(sub_events[0]).strip()]


def build_query_split_prompt(query: str) -> str:
    return f"""
You decompose a video grounding query into an ordered list of atomic sub-events (action chain).

Query:
{query}

Rules:
- Each sub-event must be a self-contained short phrase describing ONE visual action or state change.
- Preserve temporal order (earlier actions first).
- Split on commas, "then", "and then", "after", semicolons, or clear sequential clauses when they denote distinct actions.
- Do NOT split fixed phrases that describe one action (e.g. "takes her arm and walks" may stay one event if it is one continuous interaction).
- If the query describes only one action episode, return a list of length 1.
- Do not add events not implied by the query.

Subject / referent rules (CRITICAL — you must resolve all pronouns in the JSON output; no post-processing):
- EVERY sub-event MUST start with an explicit subject noun phrase (who performs the action in THIS sub-event).
- NEVER start a sub-event with He, She, They, It.
- Avoid bare him, her, his, hers, them inside sub-events when the referent could be ambiguous.
  Rewrite using full noun phrases copied or paraphrased from the query.
- When multiple people share a role (e.g. two women), keep the main actor's full phrase consistent across sub-events
  (e.g. always "the woman holding the child" for the holder) and give the other person a distinct full phrase
  (e.g. "the woman on the stone bench", "the woman in the blue coat").
- Expand relational / prepositional phrases fully; do not leave trailing "her/him" after "next to / beside / to":
  BAD: "The woman holding the child hands the child to the woman next to her"
  GOOD: "The woman holding the child hands the child to the woman on the bench next to the woman holding the child"
- Two-person simple queries:
  BAD: "He takes her arm" / "She stops"
  GOOD: "The man takes the woman's arm" / "The long-haired woman stops"

Return ONLY valid JSON:
{{
  "sub_events": [
    "sub-event 1 in English with explicit subject",
    "sub-event 2 in English with explicit subject"
  ]
}}
""".strip()


def parse_sub_events_from_text(text: str) -> List[str]:
    obj = extract_json_obj(text or "")
    if isinstance(obj, dict):
        raw = obj.get("sub_events") or obj.get("events") or obj.get("sub_events_list")
        if isinstance(raw, list):
            out = [str(x).strip() for x in raw if str(x).strip()]
            if out:
                return out
    if isinstance(obj, list):
        out = [str(x).strip() for x in obj if str(x).strip()]
        if out:
            return out
    return []


def split_query_to_sub_events(
    client: Any,
    query: str,
    max_tokens: int = 512,
) -> Dict[str, Any]:
    prompt = build_query_split_prompt(query)
    raw = client.batch_chat([prompt], images_list=[None], max_tokens=max_tokens, temperature=0.0)[0]
    sub_events = parse_sub_events_from_text(raw)
    if not sub_events:
        sub_events = [query.strip()]

    raw_sub_events = list(sub_events)
    sub_events = postprocess_sub_events(sub_events, query)

    return {
        "sub_events": sub_events,
        "raw_sub_events": raw_sub_events,
        "n_sub_events": len(sub_events),
        "skipped_composite": len(sub_events) <= 1,
        "raw_llm_output": raw,
        "use_postprocess": True,
        "subject_resolution": "llm_only",
    }
