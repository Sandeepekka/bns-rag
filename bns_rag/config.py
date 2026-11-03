"""All settings in one place. Values come from the .env file (see .env.example)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# The three new criminal laws (in force from 1 July 2024).
# `sections` is how many sections each Act has: we check our parsing against it.
LAWS = {
    "BNS": {
        "name": "Bharatiya Nyaya Sanhita, 2023",
        "replaces": "Indian Penal Code, 1860 (IPC)",
        "file": "bns.pdf",
        "sections": 358,
    },
    "BNSS": {
        "name": "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "replaces": "Code of Criminal Procedure, 1973 (CrPC)",
        "file": "bnss.pdf",
        "sections": 531,
    },
    "BSA": {
        "name": "Bharatiya Sakshya Adhiniyam, 2023",
        "replaces": "Indian Evidence Act, 1872",
        "file": "bsa.pdf",
        "sections": 170,
    },
}

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost/bns_rag")

# NVIDIA hosted models (free tier at build.nvidia.com). The API is OpenAI-compatible.
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
# Model names change over time: check https://build.nvidia.com before changing these.
EMBED_MODEL = os.getenv("EMBED_MODEL", "nvidia/nemotron-3-embed-1b")
EMBED_DIM = int(os.getenv("EMBED_DIM", "2048"))  # this model only outputs 2048 numbers
# (llama-nemotron-rerank-1b-v2 was retired on 2026-08-25; this is its replacement.)
RERANK_MODEL = os.getenv("RERANK_MODEL", "nvidia/llama-nemotron-rerank-vl-1b-v2")
RERANK_URL = os.getenv(
    "RERANK_URL",
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-nemotron-rerank-vl-1b-v2/reranking",
)
# Nemotron 3 Super: answers in about a second on the free tier.
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3-super-120b-a12b")

# Search settings
CANDIDATES = 20  # how many results each search (meaning / keyword) returns
TOP_K = 5  # how many sections we finally give the LLM
# If the reranker's best score is below this, we say "not found" instead of answering.
# Tuned on the evaluation set (eval/run_eval.py prints the best value).
# On our golden set, real questions scored about -4.0 or higher (lowest -4.02) and out-of-scope ones -6.25 or lower.
REFUSE_BELOW = float(os.getenv("REFUSE_BELOW", "-5.0"))
