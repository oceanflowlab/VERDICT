"""Parse model-generated segmentation spans."""
from __future__ import annotations

import json
import re
from typing import Dict, Any, List, Sequence


def extract_json_obj(text: str) -> Any:
    """Extract a JSON object or array from the response text."""
    if not text:
        return None

    try:
        return json.loads(text)
    except:
        pass

    patterns = [
        r'```json\s*(\{.*?\})\s*```',
        r'```\s*(\{.*?\})\s*```',
        r'```json\s*(\[.*?\])\s*```',
        r'```\s*(\[.*?\])\s*```',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except:
                pass

    start = text.find('{')
    if start != -1:
        brace_count = 0
        for i in range(start, len(text)):
            if text[i] == '{':
                brace_count += 1
            elif text[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    try:
                        return json.loads(text[start:i+1])
                    except:
                        pass
                    break

    start = text.find('[')
    if start != -1:
        bracket_count = 0
        for i in range(start, len(text)):
            if text[i] == '[':
                bracket_count += 1
            elif text[i] == ']':
                bracket_count -= 1
                if bracket_count == 0:
                    try:
                        return json.loads(text[start:i+1])
                    except:
                        pass
                    break

    return None


def parse_segmentation_output(text: str) -> List[Dict[str, Any]]:
    """Parse the model’s segmentation output."""
    obj = extract_json_obj(text or "")
    segments = []

    if isinstance(obj, dict) and "segmentation" in obj:
        seg_list = obj["segmentation"]
        if isinstance(seg_list, list):
            for item in seg_list:
                if isinstance(item, dict):
                    idx = item.get("sub_event_index")
                    if idx is None:
                        idx = item.get("index")
                    if idx is None:
                        idx = item.get("event_index")

                    start = item.get("start")
                    if start is None:
                        start = item.get("start_time")
                    if start is None:
                        start = item.get("t_start")

                    end = item.get("end")
                    if end is None:
                        end = item.get("end_time")
                    if end is None:
                        end = item.get("t_end")

                    if idx is not None and start is not None and end is not None:
                        try:
                            segments.append({
                                "sub_event_index": int(idx),
                                "start": float(start),
                                "end": float(end),
                            })
                        except (ValueError, TypeError):
                            pass

    return segments


def _format_sub_events_block(sub_events: Sequence[str]) -> str:
    """Format the ordered list of sub-events."""
    lines = []
    for i, ev in enumerate(sub_events):
        lines.append(f'{i}. "{ev}"')
    return "\n".join(lines)


def build_segmentation_prompt(
    query: str,
    sub_events: Sequence[str],
    segment_start: float,
    segment_end: float,
    n_frames: int,
) -> str:
    """Build a prompt to split the predicted interval into ordered sub-events.

    The query and ordered sub-event list describe the action. The start and end
    times are in seconds, and n_frames is the number of sampled frames. The
    prompt asks for one contiguous segment per event, covering the entire
    interval without gaps.
    """
    events_block = _format_sub_events_block(sub_events)
    n = len(sub_events)

    example_segments = []
    if n >= 2:
        mid = (segment_start + segment_end) / 2
        example_segments = [
            f'{{"sub_event_index": 0, "start": {segment_start:.2f}, "end": {mid:.2f}}}',
            f'{{"sub_event_index": 1, "start": {mid:.2f}, "end": {segment_end:.2f}}}',
        ]
        if n > 2:
            for i in range(2, n):
                example_segments.append(f'{{"sub_event_index": {i}, "start": {segment_end:.2f}, "end": {segment_end:.2f}}}')

    example_lines = ",\n    ".join(example_segments) if example_segments else '{"sub_event_index": 0, "start": 5.00, "end": 9.00}'

    return f"""You are analyzing a video clip to determine the exact timing boundaries of each sub-event in an action chain.

Task: Divide the entire time segment [{segment_start:.2f}s, {segment_end:.2f}s] into continuous, non-overlapping sub-segments. Each sub-segment must correspond to exactly one sub-event from the provided list.

Input:
- Video frames: {n_frames} sampled frames from the entire segment [{segment_start:.2f}s, {segment_end:.2f}s]
- All frames have red ellipse annotations marking the subject

Full Query:
"{query}"

Sub-events (in chronological order):
{events_block}

Requirements:
1. COMPLETE COVERAGE: The first sub-event MUST start at {segment_start:.2f}s, and the last sub-event MUST end at {segment_end:.2f}s
2. NO GAPS: Sub-segments must be continuous. If sub-event i ends at time T, sub-event i+1 must start at exactly T
3. ORDER PRESERVING: Sub-events must appear in the same order as listed above
4. BOUNDARY DETECTION: Look for visual cues indicating action transitions (e.g., change in motion direction, object interaction, pose change)
5. SINGLE ASSIGNMENT: Each sub-event should have exactly one time segment (adjacent sub-events may share boundary timestamps)
6. If two sub-events appear to happen simultaneously or are indistinguishable, assign consecutive time ranges (e.g., 5.0-6.5 and 6.5-8.0)

Return ONLY valid JSON in this exact format:
{{
  "segmentation": [
    {example_lines}
  ]
}}

CRITICAL:
- segmentation[0].start MUST be exactly {segment_start:.2f}
- segmentation[-1].end MUST be exactly {segment_end:.2f}
- For i > 0: segmentation[i].start MUST equal segmentation[i-1].end
- Use the actual sub_event_index values (0 to {n-1}) from the list above
""".strip()
