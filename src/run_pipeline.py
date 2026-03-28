"""
run_pipeline.py

Orchestrates the full Phase 1 data collection pipeline.
For each of 20 YouTube videos (10 Arabic, 10 English):
  1. Fetches the transcript
  2. Summarizes it with Claude Haiku
  3. Fetches up to 100 top-level comments
  4. Labels comments as spoiler/not_spoiler using Claude Haiku
  5. Appends results to data/dataset.csv

Prints progress and running API cost estimates after each video.
"""

import csv
import os
import sys
import time
from pathlib import Path

# Make sure src/ imports resolve when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from fetch_transcript import fetch_transcript, extract_video_id
from fetch_comments import fetch_comments
from summarize import summarize
from label_data import label_comments

# ---------------------------------------------------------------------------
# Video list — fill in real URLs before running
# Format: (url, language)  — language is "ar" or "en"
# ---------------------------------------------------------------------------
VIDEOS = [
    # --- Arabic (10 videos) ---
    ("https://youtu.be/HMergg7PKk4?si=LCmvez1hEqyavB7v", "ar"),
    ("https://youtu.be/OMP9aNXdyIM?si=QNoAhzxZbGACQKch", "ar"),
    ("https://youtu.be/Meb7VK3u610?si=4TCy92drcYr5DdTy", "ar"),
    ("https://youtu.be/ovZI1IKnRYM?si=Sy2bbsF8JSoE7-B6", "ar"),
    ("https://youtu.be/_BtJyvJUAsA?si=Qe9ZRlNqe-1Jr8G5", "ar"),
    ("https://youtu.be/TDxVOwyhb98?si=5kRGayePhNJJ7NbO", "ar"),
    ("https://youtu.be/1TeGJEg1w9o?si=wZ9te94bp-fU0tby", "ar"),
    ("https://youtu.be/J7uwPGhrDps?si=AMwJ70l2EY1ZTb5M", "ar"),
    ("https://youtu.be/wyjYdNUWaCo?si=mORNA2v_6jEADkbe", "ar"),
    ("https://youtu.be/QZaqe5rM7pQ?si=5PFQhtlVSuqJc9iW", "ar"),
    # --- English (10 videos) ---
    ("https://youtu.be/Ar5b9zF79Jo?si=eBBvdqhboxGRGg9Y", "en"),  # re9 rad brad
    ("https://youtu.be/pvAJ6NnPdMA?si=FcsAZ_pmcBbS2Wzl", "en"),  # dreem manhunt
    ("https://youtu.be/nSwewES122Q?si=PPiyseLDxqVbGGyE", "en"),  # invincible reaction
    ("https://youtu.be/d9ZJlWbnCaQ?si=6RJ9FSsVbgqhVQOL", "en"),  # guess the mil
    ("https://youtu.be/9WEQts7b8Pw?si=bXWjPF8HDZxXdst_", "en"),  # mr beast
    ("https://youtu.be/Zsa9YYnVX00?si=j2iZjh7oUYkKHDes", "en"),  # roket sim final
    ("https://youtu.be/hyx31NiUV4s?si=o1-tsEFdD-vXxhAM", "en"),  # master chef final
    ("https://youtu.be/AqWjPfz1HEg?si=CGUX9ffyb2Mkxg4O", "en"),  # first wins
    ("https://youtu.be/ApjQmxuW5jA?si=6bCd6TDcuXbWAzoI", "en"),  # brazil vs frans
    ("https://youtu.be/GRAtUF9SAFE?si=7HwIQWq6q0zGyQUW", "en"),  # onepice reaction
]

# ---------------------------------------------------------------------------
# Cost estimation constants (Claude Haiku pricing as of early 2025)
# Input:  $0.80 / 1M tokens   Output: $4.00 / 1M tokens
# Approximation: 1 token ≈ 4 characters
# ---------------------------------------------------------------------------
INPUT_COST_PER_TOKEN  = 0.80 / 1_000_000
OUTPUT_COST_PER_TOKEN = 4.00 / 1_000_000


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def run_pipeline():
    output_path = Path(__file__).parent.parent / "data" / "dataset.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["video_id", "language", "comment", "label", "confidence", "reason", "summary"]
    file_exists = output_path.exists()

    total_cost = 0.0
    total_rows = 0

    with open(output_path, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        for i, (url, lang) in enumerate(VIDEOS, start=1):
            video_id = extract_video_id(url)
            print(f"\n{'='*60}")
            print(f"Video {i}/{len(VIDEOS)}  |  ID: {video_id}  |  Language: {lang}")
            print(f"{'='*60}")

            # Step 1 — Fetch transcript
            print("Step 1: Fetching transcript...")
            transcript = fetch_transcript(url, language=lang)
            if transcript is None:
                print("  Skipping video — no transcript available.")
                continue

            # Step 2 — Summarize
            print("Step 2: Summarizing transcript...")
            summary = summarize(transcript, language=lang)
            if summary is None:
                print("  Skipping video — summarization failed.")
                continue

            # Cost estimate for summarization
            summarize_input_tokens  = estimate_tokens(transcript[:12_000]) + 200  # prompt overhead
            summarize_output_tokens = estimate_tokens(summary)
            summarize_cost = (
                summarize_input_tokens  * INPUT_COST_PER_TOKEN +
                summarize_output_tokens * OUTPUT_COST_PER_TOKEN
            )
            total_cost += summarize_cost
            print(f"  Summarization cost estimate: ${summarize_cost:.4f}")

            # Step 3 — Fetch comments
            print("Step 3: Fetching comments...")
            comments = fetch_comments(video_id)
            if not comments:
                print("  Skipping video — no comments fetched.")
                continue

            # Step 4 — Label comments
            print(f"Step 4: Labeling {len(comments)} comments...")
            labeled = label_comments(summary, comments)
            if not labeled:
                print("  Skipping video — labeling failed.")
                continue

            # Cost estimate for labeling
            label_prompt_chars = len(summary) + sum(len(c) for c in comments) + 500
            label_input_tokens  = label_prompt_chars // 4  # already chars, convert to tokens
            label_output_tokens = len(labeled) * 40  # ~40 tokens per label entry
            label_cost = (
                label_input_tokens  * INPUT_COST_PER_TOKEN +
                label_output_tokens * OUTPUT_COST_PER_TOKEN
            )
            total_cost += label_cost
            print(f"  Labeling cost estimate: ${label_cost:.4f}")

            # Step 5 — Write to CSV
            rows_written = 0
            for item in labeled:
                idx = item["index"]
                if idx >= len(comments):
                    continue
                writer.writerow({
                    "video_id":   video_id,
                    "language":   lang,
                    "comment":    comments[idx],
                    "label":      item["label"],
                    "confidence": item["confidence"],
                    "reason":     item["reason"],
                    "summary":    summary,
                })
                rows_written += 1

            total_rows += rows_written
            spoiler_count = sum(1 for item in labeled if item["label"] == "spoiler")
            print(f"  Written {rows_written} rows  |  Spoilers: {spoiler_count}  |  Not spoilers: {rows_written - spoiler_count}")
            print(f"  Running total cost: ${total_cost:.4f}  |  Running total rows: {total_rows}")

            # Pause between videos to avoid YouTube rate limiting
            if i < len(VIDEOS):
                print("  Waiting 5s before next video...")
                time.sleep(5)

    print(f"\n{'='*60}")
    print(f"Pipeline complete.")
    print(f"Total rows written: {total_rows}")
    print(f"Dataset saved to:   {output_path}")
    print(f"Estimated API cost: ${total_cost:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    run_pipeline()
