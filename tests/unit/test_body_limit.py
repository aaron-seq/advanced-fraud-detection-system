"""Protocol-level tests for the body limit, which a test client cannot express."""

import pytest

from app.utils.body_limit import BodySizeLimitMiddleware


@pytest.mark.asyncio
async def test_a_client_that_leaves_mid_body_still_gets_a_response_sent():
    """
    Returning without a response makes the middleware outside this one raise
    and log a traceback for every dropped connection.
    """
    messages = iter(
        [
            {"type": "http.request", "body": b"{", "more_body": True},
            {"type": "http.disconnect"},
        ]
    )
    sent = []

    async def app(scope, receive, send):
        raise AssertionError("an incomplete body reached the app")

    async def receive():
        return next(messages)

    async def send(message):
        sent.append(message)

    await BodySizeLimitMiddleware(app)({"type": "http"}, receive, send)

    assert sent[0]["status"] == 400
