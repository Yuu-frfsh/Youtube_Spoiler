"""
fetch_comments.py

Fetches top-level comments for a YouTube video using the YouTube Data API v3.
Returns up to 100 comments per video, filtered to those >= 10 characters.
"""

import os
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from dotenv import load_dotenv

load_dotenv()


def fetch_comments(video_id: str, max_results: int = 100) -> list[str]:
    """
    Fetch top-level comments for a YouTube video.

    Args:
        video_id:    YouTube video ID.
        max_results: Maximum number of comments to fetch (capped at 100).

    Returns:
        List of comment strings, each at least 10 characters long.
    """
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        print("  [comments] ERROR: YOUTUBE_API_KEY not set in .env")
        return []

    try:
        youtube = build("youtube", "v3", developerKey=api_key)
        comments = []
        next_page_token = None

        while len(comments) < max_results:
            batch = min(100, max_results - len(comments))
            request = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=batch,
                pageToken=next_page_token,
                textFormat="plainText",
                order="relevance",
            )
            response = request.execute()

            for item in response.get("items", []):
                text = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
                text = text.strip()
                if len(text) >= 10:
                    comments.append(text)

            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break

        print(f"  [comments] Fetched {len(comments)} comments for video {video_id}")
        return comments

    except HttpError as e:
        print(f"  [comments] ERROR: YouTube API error for video {video_id}: {e}")
        return []
    except Exception as e:
        print(f"  [comments] ERROR: Unexpected error for video {video_id}: {e}")
        return []
