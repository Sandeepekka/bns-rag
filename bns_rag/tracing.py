"""Optional tracing with Langfuse: see every question's steps, timings and model calls.

Tracing is ON only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (in .env).
Without them, `traced` changes nothing and Langfuse is never imported, so the app, the
tests and CI run exactly as before.

How it is used:

    @traced("rerank")                 # one step in the trace, with its input, output and time
    def rerank(...): ...

    note(model="...", usage={...})    # add details to the current step (no-op when off)
"""

import os

from bns_rag import config  # noqa: F401  (loads .env first, so the keys below are visible)

ENABLED = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def traced(name: str, as_type: str = "span", capture_output: bool = True):
    """Record each call of the decorated function as a step named `name`.

    as_type tells Langfuse what kind of step it is: "span" (plain step), "retriever"
    (search), "embedding" or "generation" (an LLM call: Langfuse then shows model and tokens).
    capture_output=False skips saving the return value (used for embeddings: 2,048 numbers
    per text are useless to read and would make traces huge).
    """
    if not ENABLED:
        return lambda func: func
    from langfuse import observe

    return observe(name=name, as_type=as_type, capture_output=capture_output)


def note(**details) -> None:
    """Attach details (model, usage, metadata...) to the step that is running now."""
    if not ENABLED:
        return
    from langfuse import get_client

    if "usage" in details:
        details["usage_details"] = details.pop("usage")
    get_client().update_current_generation(**details)
