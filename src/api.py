"""
api.py

FastAPI backend for Spoiler Shield. Loads the fine-tuned XLM-RoBERTa model at startup.
Endpoints:
  - POST /summarize  — return Claude summary, using cache when available
  - POST /predict    — classify a comment as spoiler/not_spoiler with confidence score
  - GET  /transcript — fetch and summarize a video's transcript server-side
  - GET  /health     — liveness check

Runs on localhost:8000 with CORS enabled for all origins.
"""
