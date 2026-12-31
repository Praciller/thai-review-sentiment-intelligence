"""Bound request bodies by the bytes received, not by the declared size."""

from __future__ import annotations

from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class RequestSizeLimitMiddleware:
    """Return ``too_large_response`` once a body passes ``max_bytes``.

    Content-Length is only a shortcut for refusing early: it is absent from
    chunked requests. The body is held here, up to the limit, and then replayed,
    so the application never starts on a request that is refused.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_bytes: int,
        too_large_response: Response,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.too_large_response = too_large_response

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        if self._declares_too_much(scope):
            await self.too_large_response(scope, receive, send)
            return

        body = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                await self.too_large_response(scope, receive, send)
                return
            body += chunk
            more_body = message.get("more_body", False)

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {
                "type": "http.request",
                "body": bytes(body),
                "more_body": False,
            }

        await self.app(scope, replay, send)

    def _declares_too_much(self, scope: Scope) -> bool:
        return any(
            name == b"content-length"
            and value.isdigit()
            and int(value) > self.max_bytes
            for name, value in scope["headers"]
        )
