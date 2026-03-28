# Spoiler Shield

A bilingual (Arabic + English) YouTube comment spoiler detector.
Uses a video's own transcript as context to decide whether a comment contains spoilers — then deploys as a Chrome extension that injects warning badges directly into YouTube.

---

## How it works

1. The video transcript is fetched and summarized by Claude Haiku (~150 tokens)
2. Each comment is paired with the summary and classified by a fine-tuned XLM-RoBERTa model
3. Spoiler comments are blurred in the browser with a clickable "⚠ Spoiler detected" badge

---

## Project structure

```
spoiler-detector/
├── data/               # Generated CSV datasets and shelve cache (git-ignored)
├── models/             # Saved model checkpoints (git-ignored)
├── results/            # Evaluation reports (git-ignored)
├── src/
│   ├── fetch_transcript.py   # Phase 1 — fetch YouTube transcripts
│   ├── fetch_comments.py     # Phase 1 — fetch YouTube comments
│   ├── summarize.py          # Phase 1 & 5 — Claude Haiku summarization (shared)
│   ├── label_data.py         # Phase 1 — Claude Haiku comment labeling
│   ├── run_pipeline.py       # Phase 1 — full data collection orchestration
│   ├── preprocess.py         # Phase 2 — cleaning, tokenization, train/val/test split
│   ├── train.py              # Phase 3 — XLM-RoBERTa fine-tuning
│   ├── evaluate.py           # Phase 4 — model evaluation and reporting
│   ├── cache.py              # Phase 5 — shelve-based summary cache
│   └── api.py                # Phase 5 — FastAPI backend
└── extension/                # Phase 6 — Chrome extension (Manifest V3)
```

---

## Setup

### 1. Clone and create environment

```bash
git clone <repo-url>
cd spoiler-detector
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env and fill in your keys:
#   ANTHROPIC_API_KEY  — from https://console.anthropic.com
#   YOUTUBE_API_KEY    — from https://console.developers.google.com (YouTube Data API v3)
```

---

## Running each phase

### Phase 1 — Data collection

Fetches transcripts and comments for 20 videos, labels them with Claude Haiku, and saves to `data/dataset.csv`.

```bash
python src/run_pipeline.py
```

Before running: open `src/run_pipeline.py` and fill in the 20 YouTube video URLs at the top of the file.

### Phase 2 — Preprocessing

Cleans, balances, and splits the dataset into train/val/test.

```bash
python src/preprocess.py
```

Output: `data/train.csv`, `data/val.csv`, `data/test.csv`

### Phase 3 — Training

Fine-tunes XLM-RoBERTa on the prepared splits.

```bash
python src/train.py
```

Output: best model checkpoint saved to `models/spoiler_detector/`

### Phase 4 — Evaluation

Runs the saved model on the test set and produces a classification report.

```bash
python src/evaluate.py
```

Output: printed metrics + `results/evaluation_report.txt`

### Phase 5 — Backend server

Starts the FastAPI server on `localhost:8000`.

```bash
uvicorn src.api:app --reload --port 8000
```

Endpoints:
- `POST /summarize` — summarize a transcript (cached)
- `POST /predict` — classify a comment
- `GET /transcript?video_id=xxx` — fetch + summarize server-side
- `GET /health` — liveness check

### Phase 6 — Chrome extension

1. Open Chrome → `chrome://extensions`
2. Enable **Developer mode**
3. Click **Load unpacked** → select the `extension/` folder
4. Navigate to any YouTube video
5. Make sure the backend server is running

---

## Design decisions

- **Consistent summarization**: Claude Haiku is used for summarization in all phases (training data, evaluation, production). This prevents training/inference mismatch.
- **Token budget**: XLM-RoBERTa input = `comment [SEP] summary`. Budget: 256 (comment) + 150 (summary) + 50 (special tokens) = 456 / 512 max.
- **Summary cache**: `shelve` persists Claude summaries by `video_id` so the same video is never summarized twice.
- **Bilingual**: XLM-RoBERTa natively handles Arabic and English in the same model.

---

## Cost estimates

| Activity | Estimated cost |
|----------|---------------|
| One-time training data collection (20 videos, ~2,000 comments) | ~$0.26 |
| Production (1,000 video visits/week, with caching) | ~$0.30–$0.60/week |

---

## Requirements

- Python 3.10+
- CUDA-capable GPU recommended for Phase 3 training (CPU will work but is slow)
- Chrome browser for Phase 6
