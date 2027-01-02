"""
Streamlit Dashboard for Advanced Fraud Detection System
Real-time analytics and model monitoring interface
"""

import logging
import time
from typing import Any

import pandas as pd
import requests
import streamlit as st

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REFRESH_SECONDS = 30

# Page configuration
st.set_page_config(
    page_title="Advanced Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


class FraudDetectionDashboard:
    """Main dashboard class for fraud detection analytics"""

    def __init__(self):
        import os

        self.api_base_url = os.getenv("API_BASE_URL", "http://localhost:8000")
        self.session = requests.Session()

        # Detection and analytics endpoints require a bearer token.
        token = os.getenv("API_TOKEN", "")
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def fetch_analytics_data(self, days_back: int = 7) -> dict[str, Any] | None:
        """
        Fetch analytics from the API. Returns None when unavailable.

        A failure is surfaced, never replaced with plausible-looking numbers.
        This previously fell back to a hardcoded 15847 transactions and 99.87%
        accuracy dated 2024, so an operator staring at a dead backend saw a
        busy, healthy system.
        """
        try:
            response = self.session.get(
                f"{self.api_base_url}/api/v1/analytics/dashboard-data",
                params={"days_back": days_back},
                timeout=10,
            )
        except requests.RequestException as exc:
            logger.warning("Analytics request failed: %s", exc)
            st.error(f"Cannot reach the API at {self.api_base_url}: {exc}")
            return None

        if response.status_code == 401:
            st.error("Unauthorized. Set API_TOKEN in the environment.")
            return None
        if response.status_code != 200:
            st.error(f"API returned {response.status_code}: {response.text[:200]}")
            return None

        try:
            return response.json()
        except requests.JSONDecodeError:
            st.error(f"{self.api_base_url} answered, but not with JSON. Is it the fraud API?")
            return None

    def fetch_health(self) -> dict[str, Any] | None:
        """Fetch real component health; None if the API is unreachable."""
        try:
            response = self.session.get(f"{self.api_base_url}/api/v1/health", timeout=5)
            return response.json() if response.status_code == 200 else None
        except requests.RequestException:
            return None

    def test_transaction(self, transaction_data: dict[str, Any]) -> dict[str, Any]:
        """Test a single transaction through the API"""
        try:
            response = self.session.post(
                f"{self.api_base_url}/api/v1/detect-fraud", json=transaction_data, timeout=10
            )
            if response.status_code == 200:
                return response.json()
            else:
                st.error(f"API Error: {response.status_code} - {response.text}")
                return None
        except Exception as e:
            st.error(f"Error testing transaction: {e!s}")
            return None

    def render_header(self):
        """Render dashboard header"""
        st.markdown(
            '<h1 class="main-header">🛡️ Advanced Fraud Detection Dashboard</h1>',
            unsafe_allow_html=True,
        )
        st.markdown("---")

    def render_summary(self, data: dict[str, Any]):
        """
        Render the recorded decisions.

        Only figures the API reports are shown. This section used to read
        fields the API does not return, so it raised KeyError whenever the
        backend was up, and it carried invented ones such as "$2.4M" saved.
        """
        transactions = data["fraud_prevention"]["transactions"]
        amount = data["fraud_prevention"]["financial_impact"]["total_processed"]

        st.subheader("Decisions")
        columns = st.columns(5)
        columns[0].metric("Transactions", f"{transactions['total']:,}")
        columns[1].metric("Approved", f"{transactions['approved']:,}")
        # The API counts "additional_auth_required" together with "review".
        columns[2].metric("Review or extra check", f"{transactions['review']:,}")
        columns[3].metric("Denied", f"{transactions['denied']:,}")
        columns[4].metric("Amount processed", f"{amount:,.2f}")
        st.caption(f"Source: {data['source']}")

    def render_models(self, data: dict[str, Any]):
        """Render volume, flag rate and latency for each model that has scored."""
        st.subheader("Models")

        if not data["model_performance"]:
            st.info("No transactions scored yet.")
            return

        st.dataframe(
            pd.DataFrame(
                {
                    "Model": stats["model_name"],
                    "Scored": stats["total_predictions"],
                    "Flagged (%)": round(100 * stats["fraud_rate"], 2),
                    "Average latency (ms)": stats["avg_latency_ms"],
                }
                for stats in data["model_performance"].values()
            ),
            hide_index=True,
        )

    @st.fragment(run_every=REFRESH_SECONDS)
    def render_analytics(self, days_back: int):
        """Fetch and render the analytics, refreshing without reloading the page."""
        data = self.fetch_analytics_data(days_back)

        if data is None:
            # Rendering zeros over absent data would look like "no fraud today"
            # rather than "no connection".
            st.warning(
                "Analytics unavailable. The transaction tester below still "
                "works if the API is reachable."
            )
            return

        self.render_summary(data)
        self.render_models(data)

    def render_transaction_tester(self):
        """Render transaction testing interface"""
        st.subheader("🧪 Test Transaction")

        # Kept for the session: a default that changes makes Streamlit replace
        # the field, and with it whatever was typed.
        if "default_transaction_id" not in st.session_state:
            st.session_state.default_transaction_id = f"TEST-{int(time.time())}"

        with st.form("transaction_test"):
            col1, col2 = st.columns(2)

            with col1:
                transaction_id = st.text_input(
                    "Transaction ID", value=st.session_state.default_transaction_id
                )
                amount = st.number_input("Amount ($)", min_value=0.01, value=100.0, step=0.01)
                transaction_type = st.selectbox(
                    "Transaction Type", ["purchase", "withdrawal", "transfer", "payment"]
                )

            with col2:
                merchant_id = st.text_input("Merchant ID", value="MERCHANT-001")
                user_id = st.text_input("User ID", value="USER-001")
                country = st.text_input("Country", value="US")

            if st.form_submit_button("🔍 Test Transaction"):
                transaction_data = {
                    "transaction_id": transaction_id,
                    "amount": amount,
                    "transaction_type": transaction_type,
                    "merchant_id": merchant_id,
                    "user_id": user_id,
                    "transaction_country": country,
                }

                with st.spinner("Analyzing transaction..."):
                    result = self.test_transaction(transaction_data)

                if result:
                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("Decision", result["decision"].replace("_", " ").title())
                        st.metric("Fraud Probability", f"{result['fraud_probability']:.3f}")
                        st.metric("Risk Score", f"{result['risk_score']:.1f}/100")
                        st.metric("Risk Level", result["risk_level"].title())
                        st.metric("Processing Time", f"{result['processing_time_ms']:.2f}ms")

                    with col2:
                        st.subheader("Explanation")
                        st.write(result["explanation"]["summary"])

                        # Absent when scoring fell back or failed.
                        key_factors = result["explanation"].get("key_factors")
                        if key_factors:
                            st.subheader("Key Factors")
                            for factor in key_factors:
                                st.write(f"• {factor['description']}")

    def render_sidebar(self):
        """Render sidebar with controls"""
        st.sidebar.header("🛡️ Fraud Detection Controls")

        # Dashboard refresh
        if st.sidebar.button("🔄 Refresh Dashboard"):
            st.rerun()

        # Time range selector
        days_back = st.sidebar.selectbox(
            "📅 Time Range",
            options=[1, 7, 14, 30],
            index=1,
            format_func=lambda x: f"Last {x} day{'s' if x > 1 else ''}",
        )

        # System status, read from /api/v1/health. These indicators were
        # previously hardcoded to green and stayed green while the backend was
        # down - a status light that cannot turn red is not a status light.
        st.sidebar.subheader("📊 System Status")
        health = self.fetch_health()

        if health is None:
            st.sidebar.error("🔴 API: Unreachable")
        else:
            st.sidebar.success("🟢 API: Online")
            for component, state in health.get("components", {}).items():
                label = component.replace("_", " ").title()
                if state == "healthy":
                    st.sidebar.success(f"🟢 {label}: healthy")
                else:
                    st.sidebar.error(f"🔴 {label}: {state}")

        # Active model, reported by the API rather than assumed. The previous
        # hardcoded XGBoost/LightGBM/CatBoost list named models that are not
        # loaded; the service serves a heuristic unless MODEL_PATH holds
        # trained artefacts.
        st.sidebar.subheader("🤖 Active Model")
        models = (health or {}).get("models") or {}
        if not models:
            st.sidebar.write("unknown")
        else:
            st.sidebar.write(f"• {models.get('active_model', 'unknown')}")
            if models.get("trained") is False:
                st.sidebar.warning("Heuristic baseline - not a trained model")

        return days_back

    def run(self):
        """Run the main dashboard"""
        self.render_header()

        # Sidebar
        days_back = self.render_sidebar()

        self.render_analytics(days_back)

        st.markdown("---")

        self.render_transaction_tester()


def main():
    """Main application entry point"""
    dashboard = FraudDetectionDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
