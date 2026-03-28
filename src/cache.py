"""
cache.py

Persistent cache for Claude-generated transcript summaries using Python's built-in shelve.
Cache key: YouTube video_id
Cache value: summary string
Cache stored at: data/summary_cache (shelve manages file extensions)

Functions:
  - get_summary(video_id) -> str | None
  - save_summary(video_id, summary) -> None
  - cache_exists(video_id) -> bool

Note: shelve is not thread-safe; acceptable for this local/demo project.
"""
