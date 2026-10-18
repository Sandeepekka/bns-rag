"""With no Langfuse keys, tracing must change nothing."""

from bns_rag import tracing


def test_traced_returns_the_same_function_when_off(monkeypatch):
    monkeypatch.setattr(tracing, "ENABLED", False)

    def f(x):
        return x * 2

    assert tracing.traced("f")(f) is f
    tracing.note(model="m", usage={"input": 1})  # must not fail or import langfuse
