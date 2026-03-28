"""
label_data.py

Labels a batch of YouTube comments as 'spoiler' or 'not_spoiler' using Claude Haiku.
All comments for a single video are batched into one API call to minimize cost.
Uses the video's transcript summary (not full transcript) as reference context.
Returns a list of labeled results with confidence and reasoning.
"""

import os
import json
import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"


def label_comments(summary: str, comments: list[str]) -> list[dict]:
    """
    Label a list of comments as spoiler or not_spoiler using Claude Haiku.

    All comments are sent in a single API call.

    Args:
        summary:  Claude-generated transcript summary for the video.
        comments: List of comment strings to classify.

    Returns:
        List of dicts, each with keys:
            index      (int)   — matches position in input comments list
            label      (str)   — "spoiler" or "not_spoiler"
            confidence (str)   — "high", "medium", or "low"
            reason     (str)   — one short sentence
        Returns empty list if the API call or JSON parsing fails.
    """
    if not comments:
        return []

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("  [label] ERROR: ANTHROPIC_API_KEY not set in .env")
        return []

    # Format comments as a numbered list for clarity
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(comments))

    system_prompt = (
        "You are a precise spoiler detection classifier for YouTube comments. "
        "You are given a video summary and a list of comments. "
        "Your output is always a valid JSON array — nothing else. "
        "You treat both Arabic and English comments correctly regardless of the summary language."
    )

    prompt = f"""Classify each comment below as a spoiler or not_spoiler based on the video summary.

═══ DEFINITIONS ═══

SPOILER — label this when the comment:
  • States a specific plot outcome, result, or event (e.g. "X wins", "Y dies", "they break up")
  • Names a character and reveals what happens to them
  • Reveals an ending, twist, or surprise — even partially
  • Is vague but clearly implies a major event a first-time viewer would not know
    (e.g. "that ending though 😭", "I can't believe what happened to X", "bro the twist killed me")
  • Warns others about a spoiler ("spoiler alert: ...") — the warning itself is a spoiler
  • References something from the summary that a viewer would not know in advance

NOT_SPOILER — label this when the comment:
  • Expresses a general reaction with no plot specifics ("this is amazing", "I cried so much")
  • Asks a question ("where was this filmed?", "what song is this?")
  • Discusses visuals, acting, editing, or music without revealing plot
  • References information clearly available before watching (title, thumbnail, official trailer)
  • Is unrelated to the video content (spam, self-promotion, off-topic)
  • Speculates about future events without confirming anything from this video

CONFIDENCE LEVELS:
  high   — the comment clearly and unambiguously fits the label
  medium — the comment probably fits, but is somewhat ambiguous or vague
  low    — you are guessing; the comment is too short, cryptic, or context-dependent

CROSS-LANGUAGE NOTE:
  Comments may be in a different language than the summary. Classify based on meaning, not language.

═══ VIDEO SUMMARY ═══
{summary}

═══ COMMENTS TO CLASSIFY ═══
Comments are numbered starting from 0, one per line, in the format:
0. [comment text]
1. [comment text]

{numbered}

═══ OUTPUT FORMAT ═══
Return ONLY a valid JSON array. No markdown. No code fences. No explanation before or after.
Every comment must have an entry. Do not skip any index.

Each item must have exactly these four fields:
  "index":      integer matching the comment number above
  "label":      "spoiler" or "not_spoiler"
  "confidence": "high", "medium", or "low"
  "reason":     one sentence — what specifically made you choose this label

Examples:
[
  {{"index": 0, "label": "spoiler",     "confidence": "high",   "reason": "Explicitly states that the main character dies in the finale."}},
  {{"index": 1, "label": "not_spoiler", "confidence": "high",   "reason": "General praise for the acting with no plot details."}},
  {{"index": 2, "label": "spoiler",     "confidence": "medium", "reason": "Vague but clearly implies a shocking ending a new viewer would not expect."}}
]"""

    try:
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model=MODEL,
            max_tokens=8096,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = message.content[0].text.strip()

        # Strip accidental markdown fences if Claude adds them despite instructions
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        results = json.loads(raw)

        # Validate structure
        validated = []
        for item in results:
            if not isinstance(item, dict):
                continue
            if item.get("label") not in ("spoiler", "not_spoiler"):
                continue
            if item.get("confidence") not in ("high", "medium", "low"):
                item["confidence"] = "low"
            validated.append({
                "index": int(item["index"]),
                "label": item["label"],
                "confidence": item["confidence"],
                "reason": str(item.get("reason", "")),
            })

        print(f"  [label] Labeled {len(validated)}/{len(comments)} comments successfully")
        return validated

    except json.JSONDecodeError as e:
        print(f"  [label] ERROR: Failed to parse JSON response: {e}")
        print(f"  [label] Raw response was: {raw[:300]}...")
        return []
    except anthropic.APIError as e:
        print(f"  [label] ERROR: Anthropic API error: {e}")
        return []
    except Exception as e:
        print(f"  [label] ERROR: Unexpected error during labeling: {e}")
        return []
