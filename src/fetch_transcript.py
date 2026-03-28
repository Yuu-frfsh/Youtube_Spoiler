"""
fetch_transcript.py

Fetches the transcript for a YouTube video using yt-dlp.
yt-dlp has robust anti-bot-detection handling and native cookie support,
making it reliable where youtube-transcript-api gets blocked.

Returns the full transcript as a single cleaned string, or None if unavailable.
"""

from pathlib import Path

import requests
import yt_dlp

_COOKIES_PATH = Path(__file__).parent.parent / "cookies.txt"


def extract_video_id(url_or_id: str) -> str:
    """Extract the video ID from a YouTube URL or return the ID as-is."""
    if "youtube.com/watch" in url_or_id:
        for part in url_or_id.split("&"):
            if "v=" in part:
                return part.split("v=")[-1]
    elif "youtu.be/" in url_or_id:
        return url_or_id.split("youtu.be/")[-1].split("?")[0]
    return url_or_id.strip()


def _parse_json3(url: str) -> str | None:
    """Download and parse a YouTube json3 subtitle URL into plain text."""
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        words = []
        for event in data.get("events", []):
            for seg in event.get("segs", []):
                text = seg.get("utf8", "").replace("\n", " ").strip()
                if text:
                    words.append(text)
        return " ".join(" ".join(words).split())
    except Exception:
        return None


def fetch_transcript(url_or_id: str, language: str = "en") -> str | None:
    """
    Fetch the transcript for a YouTube video.

    Args:
        url_or_id: YouTube video URL or video ID.
        language:  Language hint — "ar" for Arabic, "en" for English.

    Returns:
        Full transcript as a single string, or None if unavailable.
    """
    video_id = extract_video_id(url_or_id)
    url = f"https://www.youtube.com/watch?v={video_id}"
    preferred = ["ar", "ar-SA", "ar-EG"] if language == "ar" else ["en", "en-US", "en-GB"]

    ydl_opts: dict = {
        "quiet": True,
        "no_warnings": True,
    }
    if _COOKIES_PATH.exists():
        ydl_opts["cookiefile"] = str(_COOKIES_PATH)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # process=False returns raw info (with subtitle URLs) without
            # triggering format resolution, which fails when JS challenge solving
            # is unavailable. Subtitle URLs don't need format processing.
            info = ydl.extract_info(url, download=False, process=False)

        # Check manual subtitles first, then auto-generated captions
        for subs_key in ("subtitles", "automatic_captions"):
            subs: dict = info.get(subs_key) or {}

            # Try preferred languages, then fall back to anything available
            candidates = preferred + [lang for lang in subs if lang not in preferred]
            for lang in candidates:
                if lang not in subs:
                    continue
                formats: list = subs[lang]

                # json3 is easiest to parse; fall back to vtt if absent
                for fmt_name in ("json3", "vtt"):
                    for fmt in formats:
                        if fmt.get("ext") == fmt_name:
                            text = _parse_json3(fmt["url"])
                            if text:
                                print(
                                    f"  [transcript] Fetched {len(text)} chars"
                                    f" ({lang}/{fmt_name}) for video {video_id}"
                                )
                                return text

        print(f"  [transcript] WARNING: No usable transcript found for video {video_id} — skipping")
        return None

    except Exception as e:
        print(f"  [transcript] WARNING: Unexpected error for video {video_id}: {e} — skipping")
        return None
