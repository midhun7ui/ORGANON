"""
ORGANON - ASGI Fallback Application

Pure ASGI 3.0 router exposing all ORGANON REST & SSE endpoints
using Pydantic validation and OrganonAPIService.
"""

import json
from typing import Any, Callable

from pydantic import ValidationError as PydanticValidationError

from core.api.schemas import (
    FeedbackRequest,
    IngestBatchRequest,
    IngestRequest,
    QueryRequest,
)
from core.api.service import APIError, OrganonAPIService
from core.engine.orchestrator import PipelineOrchestrator


class OrganonASGIApp:
    """Zero-extra-dependency ASGI 3.0 application for ORGANON REST & SSE APIs."""

    def __init__(
        self,
        orchestrator: PipelineOrchestrator,
        *,
        manage_lifespan: bool = True,
    ) -> None:
        self.orchestrator = orchestrator
        self.service = OrganonAPIService(orchestrator)
        self.manage_lifespan = manage_lifespan

    @staticmethod
    async def _read_body(receive: Callable) -> bytes:
        chunks: list[bytes] = []
        while True:
            message = await receive()
            if message["type"] == "http.request":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            elif message["type"] == "http.disconnect":
                break
        return b"".join(chunks)

    @staticmethod
    def _decode_headers(scope: dict[str, Any]) -> dict[str, str]:
        return {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }

    @staticmethod
    async def _send_json(
        send: Callable,
        status_code: int,
        payload: dict[str, Any],
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": body,
                "more_body": False,
            }
        )

    async def _handle_lifespan(self, receive: Callable, send: Callable) -> None:
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                try:
                    if self.manage_lifespan:
                        await self.orchestrator.initialize()
                    await send({"type": "lifespan.startup.complete"})
                except Exception as exc:
                    await send({"type": "lifespan.startup.failed", "message": str(exc)})
                    return
            elif message["type"] == "lifespan.shutdown":
                try:
                    if self.manage_lifespan:
                        await self.orchestrator.close()
                    await send({"type": "lifespan.shutdown.complete"})
                except Exception as exc:
                    await send({"type": "lifespan.shutdown.failed", "message": str(exc)})
                return

    @staticmethod
    def _parse_json_model(raw_body: bytes, model_cls: Any) -> Any:
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise APIError(400, "Request body must be valid JSON.") from exc

        try:
            return model_cls.model_validate(data)
        except PydanticValidationError as exc:
            raise APIError(422, str(exc)) from exc

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable,
        send: Callable,
    ) -> None:
        scope_type = scope["type"]
        if scope_type == "lifespan":
            await self._handle_lifespan(receive, send)
            return

        if scope_type != "http":
            return

        method = scope.get("method", "GET").upper()
        path = scope.get("path", "/")
        headers = self._decode_headers(scope)

        try:
            if method == "GET" and path == "/health":
                resp = await self.service.health()
                await self._send_json(send, 200, resp.model_dump())
                return

            if method == "GET" and path == "/ready":
                resp = await self.service.ready()
                await self._send_json(send, 200, resp.model_dump())
                return

            if method == "POST" and path == "/v1/ingest":
                raw = await self._read_body(receive)
                payload = self._parse_json_model(raw, IngestRequest)
                resp = await self.service.ingest(headers, payload)
                await self._send_json(send, 200, resp.model_dump())
                return

            if method == "POST" and path == "/v1/ingest/batch":
                raw = await self._read_body(receive)
                payload = self._parse_json_model(raw, IngestBatchRequest)
                resp = await self.service.ingest_batch(headers, payload)
                await self._send_json(send, 200, resp.model_dump())
                return

            if method == "POST" and path == "/v1/query":
                raw = await self._read_body(receive)
                payload = self._parse_json_model(raw, QueryRequest)
                resp = await self.service.query(headers, payload)
                await self._send_json(send, 200, resp.model_dump())
                return

            if method == "POST" and path == "/v1/query/stream":
                raw = await self._read_body(receive)
                payload = self._parse_json_model(raw, QueryRequest)
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"text/event-stream; charset=utf-8"),
                            (b"cache-control", b"no-cache"),
                        ],
                    }
                )
                async for chunk in self.service.stream_query_sse(headers, payload):
                    await send(
                        {
                            "type": "http.response.body",
                            "body": chunk,
                            "more_body": True,
                        }
                    )
                await send(
                    {
                        "type": "http.response.body",
                        "body": b"",
                        "more_body": False,
                    }
                )
                return

            if method == "POST" and path == "/v1/feedback":
                raw = await self._read_body(receive)
                payload = self._parse_json_model(raw, FeedbackRequest)
                resp = await self.service.submit_feedback(headers, payload)
                await self._send_json(send, 201, resp.model_dump())
                return

            await self._send_json(send, 404, {"detail": f"Route not found: {method} {path}"})

        except APIError as api_err:
            await self._send_json(send, api_err.status_code, {"detail": api_err.detail})
