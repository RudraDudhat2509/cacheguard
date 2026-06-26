"""OpenTelemetry instrumentation for cache decisions.

Uses a self-contained TracerProvider (not the global singleton) so it never
fights OTEL's "provider already set" rule and stays cleanly testable. Swap the
in-memory exporter for an OTLP one to ship spans to Arize Phoenix, Grafana,
or any OTEL backend.
"""
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_provider = None
_exporter = None


def configure(exporter=None):
    """Configure the tracer with a span exporter (in-memory by default)."""
    global _provider, _exporter
    _exporter = exporter if exporter is not None else InMemorySpanExporter()
    _provider = TracerProvider()
    _provider.add_span_processor(SimpleSpanProcessor(_exporter))
    return _provider


def configure_for_test():
    return configure(InMemorySpanExporter())


def _ensure():
    if _provider is None:
        configure()


def reset_spans():
    if isinstance(_exporter, InMemorySpanExporter):
        _exporter.clear()


def get_spans():
    if isinstance(_exporter, InMemorySpanExporter):
        return list(_exporter.get_finished_spans())
    return []


def record_decision(result: dict, enabled: bool = True) -> None:
    if not enabled:
        return
    _ensure()
    tracer = _provider.get_tracer("cacheguard")
    with tracer.start_as_current_span("cache.decision") as span:
        span.set_attribute("cache.decision", result["decision"])
        span.set_attribute("cache.similarity", float(result["similarity"]))
        span.set_attribute("llm.called", bool(result["llm_called"]))
