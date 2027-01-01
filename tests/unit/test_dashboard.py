"""
Tests for the Streamlit dashboard.

The dashboard had no tests, so two breakages shipped unnoticed and had to be
caught in review: a call to `self.api_client.fetch_health()` where no
`api_client` attribute exists, and a read of `result["confidence_level"]` after
that field was removed from the API response.

Streamlit's rendering cannot be exercised without a browser session, so instead
of asserting on pixels these check the two things that actually broke - that
the attributes the code calls on itself exist, and that the response fields it
reads are really in the API schema. Both are static checks, so they catch the
error without a running server.
"""

import ast
import inspect
import re
from pathlib import Path

import pytest

from app.models.transaction_models import TransactionResponse

# The dashboard is an optional extra (see setup.py). Skip rather than error
# when it is not installed; requirements-dev.txt pulls it in so CI runs these.
pytest.importorskip("streamlit", reason="dashboard extra not installed")

SOURCE_PATH = Path(__file__).resolve().parents[2] / "dashboard" / "streamlit_app.py"
SOURCE = SOURCE_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def dashboard_module():
    import dashboard.streamlit_app as module

    return module


@pytest.fixture
def dashboard(dashboard_module):
    return dashboard_module.FraudDetectionDashboard()


class TestSelfAttributesResolve:
    """
    Every `self.X` the class touches must exist on it.

    `self.api_client.fetch_health()` raised AttributeError on every page load:
    fetch_health is a method on this same class, and no api_client attribute
    was ever assigned. Nothing failed until a human opened the page.
    """

    def test_every_self_attribute_exists(self, dashboard):
        tree = ast.parse(SOURCE)
        cls = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == "FraudDetectionDashboard"
        )

        referenced = {
            node.attr
            for node in ast.walk(cls)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        }

        missing = sorted(name for name in referenced if not hasattr(dashboard, name))

        assert not missing, f"FraudDetectionDashboard has no attribute: {missing}"


class TestResponseContract:
    """
    The dashboard may only read fields the API actually returns.

    `result["confidence_level"]` survived that field's removal from
    TransactionResponse and would have raised KeyError on the first successful
    test transaction.
    """

    def test_every_result_field_exists_in_the_response_model(self):
        read_fields = set(re.findall(r"""result\[["']([a-z_]+)["']\]""", SOURCE))

        assert read_fields, "expected the tester to read some response fields"

        unknown = sorted(read_fields - set(TransactionResponse.model_fields))

        assert not unknown, f"dashboard reads fields absent from TransactionResponse: {unknown}"


class TestPageRendersAgainstTheRealApi:
    """
    Run the whole page on a response the API really produced.

    The checks above read the source, so they passed while the page raised
    KeyError: 'transactions_processed' on every load with a working backend.
    """

    @pytest.fixture
    def page(self, monkeypatch):
        import requests
        from fastapi.testclient import TestClient
        from streamlit.testing.v1 import AppTest

        from app.core.security import create_access_token
        from app.main import app

        headers = {"Authorization": f"Bearer {create_access_token('dashboard_test')}"}

        with TestClient(app, base_url="http://localhost") as api:

            def get(self, url, params=None, timeout=None):
                path = url.removeprefix("http://localhost:8000")
                return api.get(path, params=params, headers=headers)

            monkeypatch.setattr(requests.Session, "get", get)
            monkeypatch.delenv("API_BASE_URL", raising=False)

            def render(scored=0):
                for index in range(scored):
                    response = api.post(
                        "/api/v1/detect-fraud",
                        json={
                            "transaction_id": f"dash_{index}",
                            "amount": 25.0,
                            "transaction_type": "purchase",
                        },
                        headers=headers,
                    )
                    assert response.status_code == 200
                return AppTest.from_file(str(SOURCE_PATH), default_timeout=30).run()

            yield render

    def test_an_empty_backend_renders(self, page):
        result = page()

        assert not result.exception
        assert {m.label: m.value for m in result.metric}["Transactions"] == "0"

    def test_the_figures_are_the_ones_the_api_recorded(self, page):
        result = page(scored=3)

        assert not result.exception
        metrics = {m.label: m.value for m in result.metric}
        assert metrics["Transactions"] == "3"
        assert metrics["Amount processed"] == "75.00"
        assert not any(m.delta for m in result.metric), "the API reports no comparisons"

    def test_a_decision_without_key_factors_renders(self, page, monkeypatch):
        """
        A review caused by a scoring failure explains itself with a summary
        only, and an extra check is not the same as "legitimate".
        """
        import requests

        class Reply:
            status_code = 200

            def json(self):
                return {
                    "is_fraud": False,
                    "decision": "additional_auth_required",
                    "fraud_probability": 0.5,
                    "risk_score": 60.0,
                    "risk_level": "medium",
                    "processing_time_ms": 1.0,
                    "explanation": {"summary": "Limited validation available"},
                }

        monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: Reply())
        result = page()

        next(b for b in result.button if "Test Transaction" in b.label).click().run()

        assert not result.exception
        assert {m.label: m.value for m in result.metric}["Decision"] == "Additional Auth Required"
        assert not any("LEGITIMATE" in str(m.value) for m in result.markdown)

    def test_the_typed_transaction_id_is_the_one_sent(self, page, monkeypatch):
        """The default held the current time, so each rerun replaced what was typed."""
        import time

        import requests

        sent = []

        def post(self, url, json=None, timeout=None):
            sent.append(json)
            raise requests.ConnectionError("not needed here")

        monkeypatch.setattr(requests.Session, "post", post)
        result = page()
        field = next(t for t in result.text_input if t.label == "Transaction ID")
        later = time.time() + 60
        monkeypatch.setattr(time, "time", lambda: later)

        field.input("MY-ID")
        next(b for b in result.button if "Test Transaction" in b.label).click().run()

        assert sent[0]["transaction_id"] == "MY-ID"


class TestFailureIsVisible:
    """A dead backend must look dead, not busy."""

    def test_analytics_returns_none_when_the_api_is_unreachable(self, dashboard, monkeypatch):
        import requests

        def refuse(*args, **kwargs):
            raise requests.ConnectionError("connection refused")

        monkeypatch.setattr(dashboard.session, "get", refuse)

        assert dashboard.fetch_analytics_data() is None

    def test_analytics_returns_none_when_the_reply_is_not_json(self, dashboard, monkeypatch):
        """A login page or proxy can answer 200 with HTML."""
        import requests

        reply = requests.Response()
        reply.status_code = 200
        reply._content = b"<html>"
        monkeypatch.setattr(dashboard.session, "get", lambda *args, **kwargs: reply)

        assert dashboard.fetch_analytics_data() is None

    def test_health_returns_none_when_the_api_is_unreachable(self, dashboard, monkeypatch):
        import requests

        def refuse(*args, **kwargs):
            raise requests.ConnectionError("connection refused")

        monkeypatch.setattr(dashboard.session, "get", refuse)

        assert dashboard.fetch_health() is None

    def test_no_fabricated_fallback_data_remains(self, dashboard_module):
        """
        The removed mock returned 15847 transactions and 99.87% accuracy on any
        API failure, so an operator watching a dead system saw a healthy one.

        Checked against literals in the parsed tree rather than raw text, so a
        number quoted in a comment or docstring explaining the old behaviour
        does not count as the behaviour returning.
        """
        literals = {
            node.value
            for node in ast.walk(ast.parse(SOURCE))
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
        }

        assert not hasattr(dashboard_module.FraudDetectionDashboard, "_get_mock_data")
        assert 15847 not in literals
        assert 99.87 not in literals

    def test_api_status_is_derived_from_a_health_call(self):
        """
        The indicators were hardcoded to green and stayed green while the API
        was unreachable. A status light that cannot turn red is not one.

        The literal "API: Online" still appears, but only inside the branch
        taken when a health response came back, so this asserts on the call
        rather than on the string.
        """
        tree = ast.parse(SOURCE)
        render_sidebar = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "render_sidebar"
        )

        called = {
            node.func.attr
            for node in ast.walk(render_sidebar)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }

        assert "fetch_health" in called

    def test_unreachable_api_is_reported_as_unreachable(self, dashboard, monkeypatch):
        """The red path must exist and be reachable, not just be written down."""
        monkeypatch.setattr(dashboard, "fetch_health", lambda: None)

        rendered = []
        import streamlit as st

        monkeypatch.setattr(st.sidebar, "error", lambda msg, *a, **k: rendered.append(msg))
        monkeypatch.setattr(st.sidebar, "success", lambda msg, *a, **k: rendered.append(msg))
        monkeypatch.setattr(st.sidebar, "warning", lambda msg, *a, **k: rendered.append(msg))
        monkeypatch.setattr(st.sidebar, "subheader", lambda *a, **k: None)
        monkeypatch.setattr(st.sidebar, "write", lambda *a, **k: None)
        monkeypatch.setattr(st.sidebar, "title", lambda *a, **k: None)
        monkeypatch.setattr(st.sidebar, "selectbox", lambda *a, **k: 7)

        dashboard.render_sidebar()

        assert any("Unreachable" in str(message) for message in rendered)
        assert not any("API: Online" in str(message) for message in rendered)


class TestAuthentication:
    def test_bearer_token_is_sent_when_configured(self, dashboard_module, monkeypatch):
        monkeypatch.setenv("API_TOKEN", "a-test-token")

        dashboard = dashboard_module.FraudDetectionDashboard()

        assert dashboard.session.headers["Authorization"] == "Bearer a-test-token"

    def test_no_authorization_header_without_a_token(self, dashboard_module, monkeypatch):
        monkeypatch.delenv("API_TOKEN", raising=False)

        dashboard = dashboard_module.FraudDetectionDashboard()

        assert "Authorization" not in dashboard.session.headers


class TestDemoDashboardIsLabelled:
    """
    dashboard/app.py serves random numbers. It must never be mistakable for
    real monitoring.
    """

    def test_demo_app_declares_itself(self):
        import dashboard.app as demo

        assert "DEMO" in demo.app.title

    def test_demo_page_carries_a_banner(self):
        template = (SOURCE_PATH.parent / "templates" / "index.html").read_text(encoding="utf-8")

        assert "DEMO" in template

    def test_demo_module_says_the_data_is_synthetic(self):
        import dashboard.app as demo

        assert "synthetic" in inspect.getdoc(demo).lower()


class TestDemoDashboardServes:
    """
    The demo's pages must actually render.

    Nothing exercised them, so the home page raised
    `TypeError: unhashable type: 'dict'` on every single load: it called
    `TemplateResponse("index.html", {"request": request})`, the pre-0.29
    argument order that Starlette removed, and the pinned 1.3.1 bound the
    template name to the `request` parameter. Labelling checks above all
    passed while the page itself was dead, because they read the source
    rather than calling it.
    """

    @pytest.fixture(scope="class")
    def client(self):
        from fastapi.testclient import TestClient

        import dashboard.app as demo

        return TestClient(demo.app)

    def test_the_home_page_renders(self, client):
        response = client.get("/")

        assert response.status_code == 200
        assert "DEMO" in response.text

    @pytest.mark.parametrize(
        "endpoint",
        ["/api/stats/realtime", "/api/stats/model-performance", "/api/stats/geographic"],
    )
    def test_each_stats_endpoint_responds(self, client, endpoint):
        assert client.get(endpoint).status_code == 200

    def test_timestamps_carry_an_offset(self, client):
        """
        `utcnow()` returned a naive datetime, so `isoformat()` emitted no
        offset and the browser read UTC as local time.
        """
        from datetime import datetime

        timestamp = client.get("/api/stats/realtime").json()["timestamp"]

        assert datetime.fromisoformat(timestamp).tzinfo is not None


class TestBroadcastPrunesDeadConnections:
    """
    A failed send used to hit `except: pass`, leaving the dead socket in the
    list to be retried on every subsequent tick - so the list only ever grew.
    """

    @pytest.mark.asyncio
    async def test_a_failing_connection_is_dropped(self):
        import dashboard.app as demo

        class DeadSocket:
            async def send_json(self, message):
                raise RuntimeError("socket closed")

        class LiveSocket:
            def __init__(self):
                self.received = []

            async def send_json(self, message):
                self.received.append(message)

        manager = demo.ConnectionManager()
        live = LiveSocket()
        manager.active_connections = [DeadSocket(), live]

        await manager.broadcast({"tick": 1})

        assert manager.active_connections == [live], "the dead socket was not pruned"
        assert live.received == [{"tick": 1}], "a dead peer blocked delivery to a live one"

    @pytest.mark.asyncio
    async def test_disconnecting_twice_does_not_raise(self):
        """
        `list.remove` raises ValueError on an already-pruned connection, and
        the socket's own disconnect handler runs after broadcast has pruned it.
        """
        import dashboard.app as demo

        manager = demo.ConnectionManager()
        socket = object()
        manager.active_connections = [socket]

        manager.disconnect(socket)
        manager.disconnect(socket)

        assert manager.active_connections == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
