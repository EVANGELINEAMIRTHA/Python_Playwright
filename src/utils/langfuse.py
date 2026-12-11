"""Opt-in, loopback-only Langfuse export of allowlisted operational metrics."""

import json
import math
import os
import secrets
import time

import httpx

_EVENTS = {
    "discovery",
    "index",
    "deduplication",
    "jd_extraction",
    "jd_analysis",
    "llm_request",
    "llm_usage",
    "jd_analysis_cache",
    "pdf_compile",
    "graph_start",
    "graph_resume",
    "graph_retry_analysis",
}
_OUTCOMES = {"ok", "error", "hit"}
_TOKEN_FIELDS = {"input_tokens", "output_tokens", "total_tokens"}
_MAX_RESPONSE_BYTES = 64 * 1024


class LangfuseExportError(Exception):
    """Local Langfuse configuration or export failed."""


class LocalLangfuseExporter:
    def __init__(
        self,
        *,
        port: int,
        public_key: str,
        secret_key: str,
        client: httpx.Client | None = None,
    ) -> None:
        if type(port) is not int or not 1 <= port <= 65535:
            raise LangfuseExportError("Invalid local Langfuse port")
        if not public_key.strip() or not secret_key.strip():
            raise LangfuseExportError("Local Langfuse credentials are required")
        self._url = f"http://127.0.0.1:{port}/api/public/otel/v1/traces"
        self._auth = (public_key, secret_key)
        self._client = client

    def export(self, event: str, fields: dict[str, str | int | float | None]) -> None:
        if event not in _EVENTS:
            return
        outcome = fields.get("outcome")
        attributes: list[dict[str, object]] = []
        if isinstance(outcome, str) and outcome in _OUTCOMES:
            attributes.append(
                {"key": "careerpilot.outcome", "value": {"stringValue": outcome}}
            )
        for field in sorted(_TOKEN_FIELDS):
            value = fields.get(field)
            if type(value) is int and 0 <= value <= 2**63 - 1:
                attributes.append(
                    {"key": f"careerpilot.{field}", "value": {"intValue": str(value)}}
                )
        duration_value = fields.get("duration_ms")
        duration = (
            duration_value
            if isinstance(duration_value, (int, float))
            and not isinstance(duration_value, bool)
            and 0 <= duration_value <= 86_400_000
            and math.isfinite(duration_value)
            else 0
        )
        end_ns = time.time_ns()
        start_ns = end_ns - int(duration * 1_000_000)
        span = {
            "traceId": secrets.token_hex(16),
            "spanId": secrets.token_hex(8),
            "name": event,
            "kind": 1,
            "startTimeUnixNano": str(start_ns),
            "endTimeUnixNano": str(end_ns),
            "attributes": attributes,
            "status": {"code": 2 if outcome == "error" else 1},
        }
        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {
                                "key": "service.name",
                                "value": {"stringValue": "careerpilot"},
                            }
                        ]
                    },
                    "scopeSpans": [
                        {"scope": {"name": "careerpilot.metrics"}, "spans": [span]}
                    ],
                }
            ]
        }

        def request(client: httpx.Client) -> None:
            try:
                with client.stream(
                    "POST",
                    self._url,
                    json=payload,
                    auth=self._auth,
                    headers={"x-langfuse-ingestion-version": "4"},
                    timeout=2.0,
                    follow_redirects=False,
                ) as response:
                    if response.status_code != 200:
                        raise LangfuseExportError(
                            f"Local Langfuse returned HTTP {response.status_code}"
                        )
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > _MAX_RESPONSE_BYTES:
                            raise LangfuseExportError(
                                "Local Langfuse response too large"
                            )
            except httpx.HTTPError as exc:
                raise LangfuseExportError("Local Langfuse request failed") from exc
            try:
                result = json.loads(body)
            except (ValueError, UnicodeDecodeError) as exc:
                raise LangfuseExportError("Local Langfuse response is invalid") from exc
            if not isinstance(result, dict):
                raise LangfuseExportError("Local Langfuse response is invalid")
            if result.get("partialSuccess") or result.get("partial_success"):
                raise LangfuseExportError("Local Langfuse reported partial success")

        if self._client is not None:
            request(self._client)
        else:
            with httpx.Client(trust_env=False, follow_redirects=False) as local:
                request(local)


def configured_exporter() -> LocalLangfuseExporter | None:
    enabled = os.environ.get("CAREERPILOT_LANGFUSE_ENABLED", "0")
    if enabled == "0":
        return None
    if enabled != "1":
        raise LangfuseExportError("CAREERPILOT_LANGFUSE_ENABLED must be 0 or 1")
    port = os.environ.get("CAREERPILOT_LANGFUSE_PORT", "3000")
    if not port.isascii() or not port.isdigit() or len(port) > 5:
        raise LangfuseExportError("Invalid local Langfuse port")
    return LocalLangfuseExporter(
        port=int(port),
        public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
        secret_key=os.environ.get("LANGFUSE_SECRET_KEY", ""),
    )
