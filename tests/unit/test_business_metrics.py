"""
Tests for the in-process analytics counters.

These numbers are served by /api/v1/analytics/dashboard-data, so each one has
to come from a recorded decision, and recording must not grow without limit.
"""

from src.analytics import BusinessMetricsCollector


def record(collector, count, decision="approve"):
    for index in range(count):
        collector.record_decision(
            transaction_id=f"txn_{index}", decision=decision, amount=10.0, risk_score=20.0
        )


def test_an_empty_report_states_no_trends():
    """
    The report used to say volume was "increasing" and false positives
    "decreasing" before a single transaction had been recorded.
    """
    report = BusinessMetricsCollector().generate_report()

    assert report["fraud_prevention"]["transactions"]["total"] == 0
    assert "trends" not in report


def test_only_the_newest_decisions_are_kept():
    collector = BusinessMetricsCollector(config={"max_decisions": 5})

    record(collector, 5, decision="deny")
    record(collector, 3, decision="approve")

    transactions = collector.generate_report()["fraud_prevention"]["transactions"]
    assert transactions["total"] == 5
    assert (transactions["approved"], transactions["denied"]) == (3, 2)


def test_memory_is_bounded_by_default():
    assert BusinessMetricsCollector()._decisions.maxlen is not None
