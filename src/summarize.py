"""
summarize.py

Summarizes a YouTube video transcript using Claude Haiku (claude-haiku-4-5).
Produces a ~150-token summary covering main topic, key events, outcomes, and twists.

This module is imported by both run_pipeline.py (Phase 1) and api.py (Phase 5).
The summarization method must remain identical in all phases to prevent
training/inference mismatch.
"""

import os
import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"
MAX_TRANSCRIPT_CHARS = 12_000  # ~3,000 tokens — keep cost low, stay within context


def _smart_truncate(transcript: str, max_chars: int) -> tuple[str, bool]:
    """
    Truncate a transcript by keeping the first 30% and last 30% of the budget.
    The beginning establishes characters and context; the ending holds resolutions
    and twists — the middle is safest to drop.

    Returns:
        (truncated_text, was_truncated)
    """
    if len(transcript) <= max_chars:
        return transcript, False

    head_chars = int(max_chars * 0.35)
    tail_chars = int(max_chars * 0.35)
    head = transcript[:head_chars]
    tail = transcript[-tail_chars:]
    middle_chars = len(transcript) - head_chars - tail_chars
    joined = head + f"\n\n[... {middle_chars} characters omitted ...]\n\n" + tail
    return joined, True


def summarize(transcript: str, language: str = "en") -> str | None:
    """
    Summarize a video transcript using Claude Haiku.

    Args:
        transcript: Full transcript text (Arabic or English).
        language:   Language hint — "ar" or "en". Controls summary language.

    Returns:
        Summary string (~150 tokens), or None if the API call fails.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("  [summarize] ERROR: ANTHROPIC_API_KEY not set in .env")
        return None

    truncated, was_truncated = _smart_truncate(transcript, MAX_TRANSCRIPT_CHARS)
    if was_truncated:
        print(
            f"  [summarize] Transcript smart-truncated from {len(transcript)} to "
            f"{len(truncated)} chars (head + tail, middle dropped)"
        )

    lang_instruction = (
        "Write the summary in Arabic." if language == "ar"
        else "Write the summary in English."
    )

    truncation_note = (
        "Note: this transcript was truncated due to length — the middle portion was omitted. "
        "Summarize only what is present. Do not guess or fill in missing parts.\n\n"
        if was_truncated else ""
    )

    system_prompt = (
        "You are a spoiler-reference generator. "
        "Your summaries are used internally by a spoiler detection system — "
        "they are never shown to viewers. "
        "Your job is to capture every piece of information that could be considered a spoiler. "
        "Do not soften, omit, or vague-ify outcomes. Be explicit and specific."
    )

    prompt = f"""Summarize the following video transcript in 4 to 6 sentences.

Your summary will be used as a reference to decide whether viewer comments contain spoilers.
This means you must include ALL of the following if they appear in the transcript:
- The main topic or premise of the video
- Specific character names and what happens to them
- Who wins, loses, survives, or dies — use the actual names
- Key plot twists, surprises, or revelations — state them directly, do not hint
- How the video ends or what the final outcome is

Do NOT use vague language like "a major character faces consequences" — write "Character X dies".
Do NOT omit information because it feels like a spoiler — that is the entire point.
Do NOT add opinions, analysis, or commentary.
Output only the summary, nothing else.
{lang_instruction}

{truncation_note}Transcript:
{truncated}"""

    try:
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model=MODEL,
            max_tokens=300,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        summary = message.content[0].text.strip()
        print(f"  [summarize] Summary generated ({len(summary)} chars)")
        return summary

    except anthropic.APIError as e:
        print(f"  [summarize] ERROR: Anthropic API error: {e}")
        return None
    except Exception as e:
        print(f"  [summarize] ERROR: Unexpected error during summarization: {e}")
        return None
