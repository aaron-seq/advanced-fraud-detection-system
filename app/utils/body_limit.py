"""
Request body size limit.

FastAPI parses the body before it runs the token check, so without a cap anyone
who can reach the port can make the service hold and parse an arbitrarily large
document.
"""

from fastapi.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# A batch of 1000 transactions with every feature set is about 1 MB.
MAX_BODY_BYTES = 5_000_000


class BodySizeLimitMiddleware:
    """
    Answer 413 to a body over ``max_bytes``.

    Counts what arrives instead of trusting Content-Length, which a client can
    leave out. The body is held in memory either way: the app needs all of it
    to parse the JSON.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                # Nobody reads this, but the middleware outside expects a
                # response and logs a traceback when there is none.
                await Response(status_code=400)(scope, receive, send)
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self.max_bytes:
                response = JSONResponse({"detail": "Request body too large"}, status_code=413)
                await response(scope, receive, send)
                return

        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)
