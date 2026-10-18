"""Small wrapper around NVIDIA's hosted models: embeddings, reranking and chat.

The embedding and chat APIs are OpenAI-compatible, so we use the `openai` package with
NVIDIA's address. Every call retries a few times, because the free tier sometimes
rate-limits ("429") or times out. When tracing is on (see tracing.py), each call is also
recorded in Langfuse, with its retries counted inside the same step.
"""

import requests
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from bns_rag import config
from bns_rag.tracing import note, traced

_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        if not config.NVIDIA_API_KEY:
            raise RuntimeError("NVIDIA_API_KEY is missing. Copy .env.example to .env and add it.")
        _client = OpenAI(base_url=config.NVIDIA_BASE_URL, api_key=config.NVIDIA_API_KEY,
                         timeout=60)
    return _client


retrying = retry(stop=stop_after_attempt(5), wait=wait_exponential(min=2, max=30), reraise=True)


@traced("embed", as_type="embedding", capture_output=False)
@retrying
def embed(texts: list[str], input_type: str) -> list[list[float]]:
    """Turn texts into vectors.

    input_type is "passage" for law text (at ingestion) and "query" for questions
    (at search time). The model encodes the two slightly differently; mixing them up
    quietly makes search worse.
    """
    resp = client().embeddings.create(
        model=config.EMBED_MODEL,
        input=texts,
        encoding_format="float",
        extra_body={"input_type": input_type, "truncate": "END",
                    "dimensions": config.EMBED_DIM},
    )
    note(model=config.EMBED_MODEL, usage=_usage(resp))
    return [d.embedding for d in resp.data]


@traced("rerank")
@retrying
def rerank(query: str, passages: list[str]) -> list[float]:
    """Score how well each passage answers the query. Returns one score per passage,
    in the same order as `passages` (higher = better)."""
    resp = requests.post(
        config.RERANK_URL,
        headers={"Authorization": f"Bearer {config.NVIDIA_API_KEY}", "Accept": "application/json"},
        json={
            "model": config.RERANK_MODEL,
            "query": {"text": query},
            "passages": [{"text": p} for p in passages],
            "truncate": "END",
        },
        timeout=60,
    )
    resp.raise_for_status()
    scores = [0.0] * len(passages)
    for r in resp.json()["rankings"]:  # [{"index": 3, "logit": 5.1}, ...]
        scores[r["index"]] = r["logit"]
    return scores


@traced("chat", as_type="generation")
@retrying
def chat(messages: list[dict], temperature: float = 0.1, max_tokens: int = 1024) -> str:
    resp = client().chat.completions.create(
        model=config.LLM_MODEL,
        messages=messages,
        temperature=temperature,  # low = same faithful answer every time
        max_tokens=max_tokens,
        # Nemotron 3 can "think" before answering; that is slower and not needed here.
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    note(model=config.LLM_MODEL, usage=_usage(resp),
         model_parameters={"temperature": temperature, "max_tokens": max_tokens})
    return resp.choices[0].message.content or ""


def _usage(resp) -> dict:
    """Token counts from a response, in the shape Langfuse expects."""
    u = getattr(resp, "usage", None)
    if u is None:
        return {}
    counts = {"input": u.prompt_tokens, "output": getattr(u, "completion_tokens", None)}
    return {k: v for k, v in counts.items() if v is not None}
