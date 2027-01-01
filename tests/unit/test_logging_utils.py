"""Tests for the structured log formatter."""

import json
import logging
from datetime import datetime

from src.utils.logging_utils import StructuredFormatter


def test_the_timestamp_is_valid_iso_8601():
    """It used to carry both an offset and a Z ("+00:00Z"), which parsers reject."""
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", None, None)

    timestamp = json.loads(StructuredFormatter().format(record))["timestamp"]

    assert datetime.fromisoformat(timestamp).tzinfo is not None
